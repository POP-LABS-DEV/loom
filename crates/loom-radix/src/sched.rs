use crate::fingerprint::{estimate_tokens, fingerprint, fingerprint_with_tools};
use crate::tree::{RadixTree, SlotState};
use blake3::Hasher;
use loom_core::{ClassifyPolicy, PrefixKey, SlotClass, SlotId, WorkerId};
use std::collections::HashMap;

/// One pinning decision for a chat request.
#[derive(Clone, Debug)]
pub struct AssignRequest<'a> {
    pub system: Option<&'a [u8]>,
    pub tools: Option<&'a [u8]>,
    pub messages: Option<&'a [u8]>,
    pub max_tokens: Option<u32>,
    pub client_slot: Option<i32>,
    pub session: Option<&'a str>,
    pub lane: Option<&'a str>,
    pub default_class: SlotClass,
    pub route_class: Option<SlotClass>,
    pub policy: ClassifyPolicy,
    pub checkpoint_name: Option<&'a str>,
    pub prewarm_system: Option<&'a [u8]>,
    pub now_ns: u64,
}

/// Spill policy applied when the primary pool is full.
#[derive(Clone, Debug)]
pub struct SpillSettings {
    pub min_tokens_to_spill: u32,
}

/// Next I/O or assignment step for the proxy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SlotPlan {
    Assigned {
        slot: SlotId,
        class: SlotClass,
        est_tokens: u32,
    },
    Spill {
        victim: SlotId,
        filename: String,
    },
    Restore {
        slot: SlotId,
        filename: String,
    },
    Evict {
        victim: SlotId,
    },
}

/// A prefix whose KV cache lives in a checkpoint file.
#[derive(Clone, Debug)]
pub struct SpilledSession {
    pub key: PrefixKey,
    pub session: Option<String>,
    pub filename: String,
    pub est_tokens: u32,
    pub last_used_ns: u64,
}

/// Protected primary vs ephemeral slot pools plus prefix affinity.
#[derive(Debug)]
pub struct SlotScheduler {
    worker_id: WorkerId,
    slots: Vec<SlotState>,
    tree: RadixTree,
    sessions: HashMap<String, SlotId>,
    spilled: Vec<SpilledSession>,
    primary: Vec<u32>,
    ephemeral: Vec<u32>,
}

impl SlotScheduler {
    pub fn new(worker_id: impl Into<String>, primary: Vec<u32>, ephemeral: Vec<u32>) -> Self {
        let worker_id = WorkerId(worker_id.into());
        let mut ids = primary.clone();
        ids.extend(ephemeral.iter().copied());
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            ids.push(0);
        }
        let slots = ids
            .iter()
            .map(|id| SlotState {
                worker_id: worker_id.clone(),
                slot_id: SlotId(*id),
                class: if primary.contains(id) {
                    SlotClass::Primary
                } else {
                    SlotClass::Ephemeral
                },
                last_used_ns: 0,
                est_tokens: 0,
                checkpoint_path: None,
                key: PrefixKey::default(),
                session: None,
                occupied: false,
            })
            .collect();
        Self {
            worker_id,
            slots,
            tree: RadixTree::new(),
            sessions: HashMap::new(),
            spilled: Vec::new(),
            primary: if primary.is_empty() { vec![0] } else { primary },
            ephemeral,
        }
    }

    pub fn from_worker(
        worker_id: &str,
        slots_total: Option<u32>,
        primary_slots: Option<&[u32]>,
        ephemeral_slots: Option<&[u32]>,
    ) -> Self {
        let total = slots_total.unwrap_or(1).max(1);
        let primary = primary_slots
            .map(|slots| slots.to_vec())
            .unwrap_or_else(|| if total >= 2 { vec![0, 1] } else { vec![0] });
        let ephemeral = ephemeral_slots
            .map(|slots| slots.to_vec())
            .unwrap_or_else(|| (0..total).filter(|id| !primary.contains(id)).collect());
        Self::new(worker_id, primary, ephemeral)
    }

    pub fn slots(&self) -> &[SlotState] {
        &self.slots
    }

    pub fn spilled(&self) -> &[SpilledSession] {
        &self.spilled
    }

    pub fn assign(&mut self, req: AssignRequest<'_>) -> (SlotId, PrefixKey, SlotClass, u32) {
        match self.plan(req, None) {
            SlotPlan::Assigned {
                slot,
                class,
                est_tokens,
            } => {
                let key = self
                    .slot(slot)
                    .map(|state| state.key.clone())
                    .unwrap_or_default();
                (slot, key, class, est_tokens)
            }
            SlotPlan::Spill { .. } | SlotPlan::Restore { .. } | SlotPlan::Evict { .. } => {
                unreachable!("assign() is only used with spill disabled")
            }
        }
    }

    pub fn plan(&mut self, req: AssignRequest<'_>, spill: Option<&SpillSettings>) -> SlotPlan {
        let key = fingerprint_with_tools(req.system, req.tools, req.messages);
        let est_tokens = estimate_tokens(req.system, req.messages);
        let class = classify(
            req.lane,
            req.session.is_some(),
            req.max_tokens,
            est_tokens,
            req.default_class,
            req.route_class,
            &req.policy,
        );
        let filename = req
            .checkpoint_name
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| checkpoint_filename(&key));

        if let Some(client) = req.client_slot
            && client >= 0
            && let Some(slot) = self.slot_mut(SlotId(client as u32))
        {
            let id = slot.slot_id;
            self.bind(id, key, class, est_tokens, req.session, req.now_ns);
            return SlotPlan::Assigned {
                slot: id,
                class,
                est_tokens,
            };
        }

        if let Some(session) = req.session
            && let Some(id) = self.sessions.get(session).copied()
            && self.slot_allowed(id, class)
        {
            self.bind(id, key, class, est_tokens, req.session, req.now_ns);
            return SlotPlan::Assigned {
                slot: id,
                class,
                est_tokens,
            };
        }

        if let Some(id) = self.best_affinity(&key, class, req.session) {
            self.bind(id, key, class, est_tokens, req.session, req.now_ns);
            return SlotPlan::Assigned {
                slot: id,
                class,
                est_tokens,
            };
        }

        if let Some(spilled) = self
            .find_spilled(req.session, &key)
            .or_else(|| self.find_prewarm(req.prewarm_system))
        {
            let restore_name = spilled.filename.clone();
            if let Some(free) = self.free_slot(class) {
                return SlotPlan::Restore {
                    slot: free,
                    filename: restore_name,
                };
            }
            if let Some(victim) = self.spill_victim(class, spill) {
                return SlotPlan::Spill {
                    victim,
                    filename: self.victim_filename(victim),
                };
            }
            if let Some(victim) = self.lru_occupied(class) {
                return SlotPlan::Evict { victim };
            }
        }

        if class == SlotClass::Primary
            && self.free_slot(class).is_none()
            && let Some(victim) = self.spill_victim(class, spill)
        {
            return SlotPlan::Spill {
                victim,
                filename: self.victim_filename(victim),
            };
        }

        let id = self.pick_slot(class);
        self.bind(id, key, class, est_tokens, req.session, req.now_ns);
        let _ = filename;
        SlotPlan::Assigned {
            slot: id,
            class,
            est_tokens,
        }
    }

    pub fn mark_spilled(&mut self, slot: SlotId, filename: String, now_ns: u64) {
        let Some(state) = self.slot(slot).cloned() else {
            return;
        };
        self.tree.remove_slot(slot);
        if let Some(session) = state.session.clone() {
            self.sessions.remove(&session);
        }
        self.spilled.retain(|item| item.filename != filename);
        self.spilled.push(SpilledSession {
            key: state.key.clone(),
            session: state.session.clone(),
            filename: filename.clone(),
            est_tokens: state.est_tokens,
            last_used_ns: now_ns,
        });
        if let Some(state) = self.slot_mut(slot) {
            state.occupied = false;
            state.checkpoint_path = Some(filename);
            state.session = None;
            state.key = PrefixKey::default();
            state.est_tokens = 0;
        }
    }

    pub fn mark_restored(
        &mut self,
        slot: SlotId,
        filename: &str,
        class: SlotClass,
        session: Option<&str>,
        now_ns: u64,
    ) -> Option<SpilledSession> {
        let idx = self
            .spilled
            .iter()
            .position(|item| item.filename == filename)?;
        let spilled = self.spilled.remove(idx);
        self.bind(
            slot,
            spilled.key.clone(),
            class,
            spilled.est_tokens,
            session.or(spilled.session.as_deref()),
            now_ns,
        );
        if let Some(state) = self.slot_mut(slot) {
            state.checkpoint_path = None;
        }
        Some(spilled)
    }

    pub fn drop_spilled_file(&mut self, filename: &str) {
        self.spilled.retain(|item| item.filename != filename);
        for slot in &mut self.slots {
            if slot.checkpoint_path.as_deref() == Some(filename) {
                slot.checkpoint_path = None;
            }
        }
    }

    pub fn mark_free(&mut self, slot: SlotId) {
        self.tree.remove_slot(slot);
        if let Some(session) = self.slot(slot).and_then(|state| state.session.clone()) {
            self.sessions.remove(&session);
        }
        if let Some(state) = self.slot_mut(slot) {
            state.occupied = false;
            state.checkpoint_path = None;
            state.session = None;
            state.key = PrefixKey::default();
            state.est_tokens = 0;
        }
    }

    pub fn idle_slot(&self, class: SlotClass) -> SlotId {
        self.free_slot(class)
            .or_else(|| self.lru_occupied(class))
            .unwrap_or(SlotId(0))
    }

    pub fn primary_occupied(&self) -> Vec<SlotId> {
        self.slots
            .iter()
            .filter(|slot| slot.occupied && self.primary.contains(&slot.slot_id.0))
            .map(|slot| slot.slot_id)
            .collect()
    }

    pub fn register_prewarm(
        &mut self,
        key: PrefixKey,
        filename: String,
        est_tokens: u32,
        now_ns: u64,
    ) {
        self.spilled.retain(|item| item.filename != filename);
        self.spilled.push(SpilledSession {
            key,
            session: None,
            filename,
            est_tokens,
            last_used_ns: now_ns,
        });
    }

    fn find_prewarm(&self, system: Option<&[u8]>) -> Option<&SpilledSession> {
        let system = system?;
        if system.is_empty() {
            return None;
        }
        let key = fingerprint(Some(system), None);
        self.spilled
            .iter()
            .find(|item| item.session.is_none() && item.key == key)
    }

    fn find_spilled(&self, session: Option<&str>, key: &PrefixKey) -> Option<&SpilledSession> {
        if let Some(session) = session
            && let Some(found) = self
                .spilled
                .iter()
                .find(|item| item.session.as_deref() == Some(session))
        {
            return Some(found);
        }
        if key.is_empty() {
            return None;
        }
        self.spilled.iter().find(|item| {
            if item.session.is_some() && item.session.as_deref() != session {
                return false;
            }
            let lcp = key.lcp(&item.key);
            lcp > 0 && lcp + 1 >= item.key.chunks.len()
        })
    }

    fn free_slot(&self, class: SlotClass) -> Option<SlotId> {
        self.pool(class)
            .iter()
            .copied()
            .find(|id| self.slot(SlotId(*id)).is_some_and(|slot| !slot.occupied))
            .map(SlotId)
    }

    fn lru_occupied(&self, class: SlotClass) -> Option<SlotId> {
        self.pool(class)
            .iter()
            .copied()
            .filter_map(|id| self.slot(SlotId(id)))
            .filter(|slot| slot.occupied)
            .min_by_key(|slot| slot.last_used_ns)
            .map(|slot| slot.slot_id)
    }

    fn spill_victim(&self, class: SlotClass, spill: Option<&SpillSettings>) -> Option<SlotId> {
        let settings = spill?;
        if class != SlotClass::Primary {
            return None;
        }
        self.pool(class)
            .iter()
            .copied()
            .filter_map(|id| self.slot(SlotId(id)))
            .filter(|slot| slot.occupied && slot.est_tokens >= settings.min_tokens_to_spill)
            .min_by_key(|slot| slot.last_used_ns)
            .map(|slot| slot.slot_id)
    }

    fn victim_filename(&self, slot: SlotId) -> String {
        self.slot(slot)
            .map(|state| checkpoint_filename(&state.key))
            .unwrap_or_else(|| format!("slot-{}.bin", slot.0))
    }

    fn best_affinity(
        &self,
        key: &PrefixKey,
        class: SlotClass,
        session: Option<&str>,
    ) -> Option<SlotId> {
        if key.is_empty() {
            return None;
        }
        if let Some((id, matched)) = self.tree.longest_prefix(key)
            && self.prefix_reusable(id, key, matched)
            && self.slot_allowed(id, class)
            && self.session_compatible(id, session)
        {
            return Some(id);
        }
        self.slots
            .iter()
            .filter(|slot| {
                slot.occupied
                    && self.slot_allowed(slot.slot_id, class)
                    && self.session_compatible(slot.slot_id, session)
            })
            .map(|slot| (slot.slot_id, key.lcp(&slot.key), slot.key.chunks.len()))
            .filter(|(_, lcp, stored)| *lcp > 0 && lcp + 1 >= *stored)
            .max_by_key(|(_, lcp, stored)| (*lcp, *stored))
            .map(|(id, _, _)| id)
    }

    fn session_compatible(&self, slot: SlotId, session: Option<&str>) -> bool {
        let Some(bound) = self.slot(slot).and_then(|state| state.session.as_deref()) else {
            return true;
        };
        session.is_none_or(|requested| requested == bound)
    }

    fn prefix_reusable(&self, slot: SlotId, key: &PrefixKey, matched: usize) -> bool {
        let Some(state) = self.slot(slot) else {
            return false;
        };
        if !state.occupied || state.key.is_empty() {
            return false;
        }
        // A growing conversation keeps every chunk but the rewritten tail.
        matched + 1 >= state.key.chunks.len() && matched > 0 && key.lcp(&state.key) == matched
    }

    fn pick_slot(&self, class: SlotClass) -> SlotId {
        if let Some(free) = self.free_slot(class) {
            return free;
        }
        self.pool(class)
            .iter()
            .copied()
            .min_by_key(|id| {
                self.slot(SlotId(*id))
                    .map(|slot| slot.last_used_ns)
                    .unwrap_or(0)
            })
            .map(SlotId)
            .unwrap_or(SlotId(0))
    }

    fn pool(&self, class: SlotClass) -> &[u32] {
        match class {
            SlotClass::Primary => &self.primary,
            SlotClass::Ephemeral if !self.ephemeral.is_empty() => &self.ephemeral,
            SlotClass::Ephemeral => &self.primary,
        }
    }

    fn slot_allowed(&self, slot: SlotId, class: SlotClass) -> bool {
        self.pool(class).contains(&slot.0)
    }

    fn bind(
        &mut self,
        slot: SlotId,
        key: PrefixKey,
        class: SlotClass,
        est_tokens: u32,
        session: Option<&str>,
        now_ns: u64,
    ) {
        self.tree.remove_slot(slot);
        if !key.is_empty() {
            self.tree.insert(&key, slot);
        }
        if let Some(previous) = self.slot(slot).and_then(|state| state.session.clone())
            && session != Some(previous.as_str())
        {
            self.sessions.remove(&previous);
        }
        if let Some(session) = session {
            self.sessions.insert(session.to_string(), slot);
        }
        let worker_id = self.worker_id.clone();
        if let Some(state) = self.slot_mut(slot) {
            state.class = class;
            state.last_used_ns = now_ns;
            state.est_tokens = est_tokens;
            state.key = key;
            state.session = session.map(ToOwned::to_owned);
            state.occupied = true;
            state.worker_id = worker_id;
        }
    }

    fn slot(&self, id: SlotId) -> Option<&SlotState> {
        self.slots.iter().find(|slot| slot.slot_id == id)
    }

    fn slot_mut(&mut self, id: SlotId) -> Option<&mut SlotState> {
        self.slots.iter_mut().find(|slot| slot.slot_id == id)
    }
}

/// Classify a chat request into the protected or ephemeral pool.
pub fn classify(
    lane: Option<&str>,
    has_session: bool,
    max_tokens: Option<u32>,
    est_tokens: u32,
    default_class: SlotClass,
    route_class: Option<SlotClass>,
    policy: &ClassifyPolicy,
) -> SlotClass {
    if let Some(class) = route_class {
        return class;
    }
    if lane.is_some_and(|value| value.eq_ignore_ascii_case(&policy.eco_lane_value)) {
        return SlotClass::Ephemeral;
    }
    if has_session || est_tokens > policy.primary_token_threshold {
        return SlotClass::Primary;
    }
    if max_tokens.is_some_and(|n| n <= policy.ephemeral_max_tokens)
        && est_tokens < policy.ephemeral_token_ceiling
    {
        return SlotClass::Ephemeral;
    }
    default_class
}

pub fn checkpoint_filename(key: &PrefixKey) -> String {
    let mut hasher = Hasher::new();
    for chunk in &key.chunks {
        hasher.update(&chunk.to_le_bytes());
    }
    format!("{}.bin", hasher.finalize().to_hex())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fingerprint::fingerprint;

    fn sched() -> SlotScheduler {
        SlotScheduler::new("gpu-primary", vec![0, 1], vec![2, 3])
    }

    fn req<'a>(
        system: &'a [u8],
        messages: &'a [u8],
        max_tokens: Option<u32>,
        session: Option<&'a str>,
        lane: Option<&'a str>,
        now: u64,
    ) -> AssignRequest<'a> {
        AssignRequest {
            system: Some(system),
            tools: None,
            messages: Some(messages),
            max_tokens,
            client_slot: None,
            session,
            lane,
            default_class: SlotClass::Primary,
            route_class: None,
            policy: ClassifyPolicy::default(),
            checkpoint_name: None,
            prewarm_system: None,
            now_ns: now,
        }
    }

    fn assign<'a>(
        sched: &mut SlotScheduler,
        system: &'a [u8],
        messages: &'a [u8],
        max_tokens: Option<u32>,
        session: Option<&'a str>,
        lane_eco: bool,
        now: u64,
    ) -> u32 {
        sched
            .assign(req(
                system,
                messages,
                max_tokens,
                session,
                lane_eco.then_some("eco"),
                now,
            ))
            .0
            .0
    }

    #[test]
    fn pins_growing_primary_session() {
        let mut sched = sched();
        let system = br#""You are a coding agent with a long repo brief.""#;
        let t1 = br#"[{"role":"user","content":"inspect loom-radix"}]"#;
        let t2 = br#"[{"role":"user","content":"inspect loom-radix"},{"role":"assistant","content":"reading"},{"role":"user","content":"continue"}]"#;
        let a = assign(&mut sched, system, t1, Some(128), Some("main"), false, 1);
        let b = assign(&mut sched, system, t2, Some(128), Some("main"), false, 2);
        assert_eq!(a, b);
        assert!(a <= 1);
    }

    #[test]
    fn ephemeral_never_takes_primary_slot() {
        let mut sched = sched();
        let primary_sys = br#""coding""#;
        let primary_msg = br#"[{"role":"user","content":"long session"}]"#;
        let primary = assign(
            &mut sched,
            primary_sys,
            primary_msg,
            Some(512),
            Some("main"),
            false,
            1,
        );
        let sub = assign(
            &mut sched,
            br#""title""#,
            br#"[{"role":"user","content":"name this"}]"#,
            Some(16),
            None,
            true,
            2,
        );
        assert!(primary <= 1);
        assert!(sub >= 2);
        let again = assign(
            &mut sched,
            primary_sys,
            primary_msg,
            Some(512),
            Some("main"),
            false,
            3,
        );
        assert_eq!(again, primary);
    }

    #[test]
    fn interleaved_trace_keeps_primary_affinity() {
        let mut sched = sched();
        let system = b"\"coding-system\"";
        let mut messages = String::from("[{\"role\":\"user\",\"content\":\"turn-0\"}]");
        let first = assign(
            &mut sched,
            system,
            messages.as_bytes(),
            Some(64),
            Some("main"),
            false,
            1,
        );
        for turn in 1..20 {
            let _ = assign(
                &mut sched,
                b"\"title\"",
                format!("[{{\"role\":\"user\",\"content\":\"title-{turn}\"}}]").as_bytes(),
                Some(8),
                None,
                true,
                10 + turn,
            );
            messages = format!(
                "[{{\"role\":\"user\",\"content\":\"turn-0\"}},{{\"role\":\"assistant\",\"content\":\"ok-{turn}\"}},{{\"role\":\"user\",\"content\":\"turn-{turn}\"}}]"
            );
            if turn > 1 {
                messages = format!(
                    "[{{\"role\":\"user\",\"content\":\"turn-0\"}},{}{{\"role\":\"user\",\"content\":\"turn-{turn}\"}}]",
                    (1..turn)
                        .map(|i| format!(
                            "{{\"role\":\"assistant\",\"content\":\"ok-{i}\"}},{{\"role\":\"user\",\"content\":\"turn-{i}\"}},"
                        ))
                        .collect::<String>()
                );
            }
            let slot = assign(
                &mut sched,
                system,
                messages.as_bytes(),
                Some(64),
                Some("main"),
                false,
                40 + turn,
            );
            assert_eq!(slot, first, "primary moved on turn {turn}");
        }
        let key = fingerprint(Some(system), Some(messages.as_bytes()));
        assert!(!key.is_empty());
    }

    #[test]
    fn full_primary_pool_plans_spill() {
        let mut sched = sched();
        let spill = SpillSettings {
            min_tokens_to_spill: 1,
        };
        let long = "x".repeat(64);
        for (i, session) in ["a", "b"].iter().enumerate() {
            let messages = format!("[{{\"role\":\"user\",\"content\":\"{long}-{session}\"}}]");
            let plan = sched.plan(
                req(
                    b"\"sys\"",
                    messages.as_bytes(),
                    Some(512),
                    Some(session),
                    None,
                    i as u64 + 1,
                ),
                Some(&spill),
            );
            assert!(matches!(plan, SlotPlan::Assigned { slot, .. } if slot.0 <= 1));
        }
        let messages = format!("[{{\"role\":\"user\",\"content\":\"{long}-c\"}}]");
        let plan = sched.plan(
            req(
                b"\"sys\"",
                messages.as_bytes(),
                Some(512),
                Some("c"),
                None,
                3,
            ),
            Some(&spill),
        );
        assert!(matches!(plan, SlotPlan::Spill { victim, .. } if victim.0 <= 1));
        if let SlotPlan::Spill { filename, .. } = plan {
            assert!(filename.len() <= 255, "{filename}");
            assert!(!filename.contains('/'));
        }
    }

    #[test]
    fn distinct_sessions_keep_shared_prefixes_apart() {
        let mut sched = sched();
        let spill = SpillSettings {
            min_tokens_to_spill: 1,
        };
        let shared = "token ".repeat(80);
        let mut assigned = Vec::new();
        let mut slot_session = [""; 2];
        for (i, session) in ["a", "b"].iter().enumerate() {
            let messages = format!("[{{\"role\":\"user\",\"content\":\"{shared}{session}\"}}]");
            let plan = sched.plan(
                req(
                    b"\"sys\"",
                    messages.as_bytes(),
                    Some(512),
                    Some(session),
                    None,
                    i as u64 + 1,
                ),
                Some(&spill),
            );
            match plan {
                SlotPlan::Assigned { slot, .. } => {
                    assigned.push(slot.0);
                    slot_session[slot.0 as usize] = session;
                }
                other => panic!("expected assign, got {other:?}"),
            }
        }
        assigned.sort_unstable();
        assigned.dedup();
        assert_eq!(assigned, vec![0, 1]);
        let messages = format!("[{{\"role\":\"user\",\"content\":\"{shared}c\"}}]");
        let plan = sched.plan(
            req(
                b"\"sys\"",
                messages.as_bytes(),
                Some(512),
                Some("c"),
                None,
                3,
            ),
            Some(&spill),
        );
        let SlotPlan::Spill { victim, filename } = plan else {
            panic!("expected spill, got {plan:?}");
        };
        let spilled_session = slot_session[victim.0 as usize];
        sched.mark_spilled(victim, filename, 4);
        let plan = sched.plan(
            req(
                b"\"sys\"",
                messages.as_bytes(),
                Some(512),
                Some("c"),
                None,
                5,
            ),
            Some(&spill),
        );
        assert!(
            matches!(plan, SlotPlan::Assigned { slot, .. } if slot == victim),
            "incoming session must take the freed slot, got {plan:?}"
        );
        let restore = sched.plan(
            req(
                b"\"sys\"",
                format!("[{{\"role\":\"user\",\"content\":\"{shared}{spilled_session}\"}}]")
                    .as_bytes(),
                Some(512),
                Some(spilled_session),
                None,
                6,
            ),
            Some(&spill),
        );
        assert!(
            matches!(restore, SlotPlan::Spill { .. }),
            "full pool should spill before restoring {spilled_session}, got {restore:?}"
        );
    }

    #[test]
    fn dropped_spill_file_is_not_restored() {
        let mut sched = sched();
        let spill = SpillSettings {
            min_tokens_to_spill: 1,
        };
        let long = "x".repeat(64);
        for (i, session) in ["a", "b"].iter().enumerate() {
            let messages = format!("[{{\"role\":\"user\",\"content\":\"{long}-{session}\"}}]");
            let plan = sched.plan(
                req(
                    b"\"sys\"",
                    messages.as_bytes(),
                    Some(512),
                    Some(session),
                    None,
                    i as u64 + 1,
                ),
                Some(&spill),
            );
            assert!(matches!(plan, SlotPlan::Assigned { .. }));
        }
        let messages = format!("[{{\"role\":\"user\",\"content\":\"{long}-c\"}}]");
        let plan = sched.plan(
            req(
                b"\"sys\"",
                messages.as_bytes(),
                Some(512),
                Some("c"),
                None,
                3,
            ),
            Some(&spill),
        );
        let SlotPlan::Spill { victim, filename } = plan else {
            panic!("expected spill, got {plan:?}");
        };
        sched.mark_spilled(victim, filename.clone(), 4);
        sched.drop_spilled_file(&filename);
        assert!(sched.spilled().is_empty());
        let restore = sched.plan(
            req(
                b"\"sys\"",
                format!("[{{\"role\":\"user\",\"content\":\"{long}-a\"}}]").as_bytes(),
                Some(512),
                Some("a"),
                None,
                5,
            ),
            Some(&spill),
        );
        assert!(
            !matches!(restore, SlotPlan::Restore { .. }),
            "evicted checkpoint must not restore, got {restore:?}"
        );
    }

    #[test]
    fn prewarm_snapshot_restores_a_matching_cold_session() {
        let mut sched = sched();
        let prompt = b"AGENTS.md\nrepo rules";
        sched.register_prewarm(
            fingerprint(Some(prompt), None),
            "repo-abcd.bin".to_string(),
            32,
            1,
        );
        let mut request = req(
            b"\"other\"",
            br#"[{"role":"system","content":"AGENTS.md\nrepo rules"},{"role":"user","content":"hi"}]"#,
            Some(16),
            Some("cold"),
            None,
            2,
        );
        request.prewarm_system = Some(prompt);
        let plan = sched.plan(request, None);
        assert!(
            matches!(plan, SlotPlan::Restore { ref filename, .. } if filename == "repo-abcd.bin"),
            "matching cold session should restore prewarm, got {plan:?}"
        );
    }

    #[test]
    fn prewarm_restore_evicts_short_occupied_slots() {
        let mut sched = sched();
        let occupy = |sched: &mut SlotScheduler, session: &str, now: u64| {
            let plan = sched.plan(
                req(
                    b"\"short\"",
                    format!("[{{\"role\":\"user\",\"content\":\"{session}\"}}]").as_bytes(),
                    Some(8),
                    Some(session),
                    None,
                    now,
                ),
                Some(&SpillSettings {
                    min_tokens_to_spill: 8192,
                }),
            );
            assert!(
                matches!(plan, SlotPlan::Assigned { .. }),
                "short chat should assign, got {plan:?}"
            );
        };
        occupy(&mut sched, "a", 1);
        occupy(&mut sched, "b", 2);
        let prompt = b"AGENTS.md\nrepo rules";
        sched.register_prewarm(
            fingerprint(Some(prompt), None),
            "repo-abcd.bin".to_string(),
            32,
            3,
        );
        let mut request = req(
            b"\"other\"",
            br#"[{"role":"system","content":"AGENTS.md\nrepo rules"},{"role":"user","content":"hi"}]"#,
            Some(16),
            Some("cold"),
            None,
            4,
        );
        request.prewarm_system = Some(prompt);
        let plan = sched.plan(
            request,
            Some(&SpillSettings {
                min_tokens_to_spill: 8192,
            }),
        );
        let SlotPlan::Evict { victim } = plan else {
            panic!("occupied short slots should evict before prewarm restore, got {plan:?}");
        };
        sched.mark_free(victim);
        let mut request = req(
            b"\"other\"",
            br#"[{"role":"system","content":"AGENTS.md\nrepo rules"},{"role":"user","content":"hi"}]"#,
            Some(16),
            Some("cold"),
            None,
            5,
        );
        request.prewarm_system = Some(prompt);
        let restore = sched.plan(
            request,
            Some(&SpillSettings {
                min_tokens_to_spill: 8192,
            }),
        );
        assert!(
            matches!(restore, SlotPlan::Restore { ref filename, .. } if filename == "repo-abcd.bin"),
            "matching cold session should restore after eviction, got {restore:?}"
        );
    }
}
