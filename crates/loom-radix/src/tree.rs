use loom_core::{PrefixKey, SlotClass, SlotId, WorkerId};

/// Resident slot binding stored at a prefix leaf.
#[derive(Clone, Debug)]
pub struct SlotState {
    pub worker_id: WorkerId,
    pub slot_id: SlotId,
    pub class: SlotClass,
    pub last_used_ns: u64,
    pub est_tokens: u32,
    pub checkpoint_path: Option<String>,
    pub key: PrefixKey,
    pub session: Option<String>,
    pub occupied: bool,
}

#[derive(Clone, Debug, Default)]
struct Node {
    label: Vec<u64>,
    children: Vec<Node>,
    leaf: Option<SlotId>,
}

/// Compressed radix tree from `PrefixKey` chunks to slot ids.
#[derive(Clone, Debug, Default)]
pub struct RadixTree {
    root: Node,
}

impl RadixTree {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: &PrefixKey, slot: SlotId) {
        if key.is_empty() {
            self.root.leaf = Some(slot);
            return;
        }
        insert_at(&mut self.root, &key.chunks, slot);
    }

    pub fn remove_slot(&mut self, slot: SlotId) {
        remove_slot_at(&mut self.root, slot);
    }

    /// Longest stored prefix of `key`, if any chunk matches.
    pub fn longest_prefix(&self, key: &PrefixKey) -> Option<(SlotId, usize)> {
        if key.is_empty() {
            return self.root.leaf.map(|slot| (slot, 0));
        }
        let mut node = &self.root;
        let mut offset = 0;
        let mut best = node.leaf.map(|slot| (slot, 0));
        while offset < key.chunks.len() {
            let Some(child) = node
                .children
                .iter()
                .find(|child| child.label.first() == key.chunks.get(offset))
            else {
                break;
            };
            let shared = child
                .label
                .iter()
                .zip(key.chunks[offset..].iter())
                .take_while(|(a, b)| a == b)
                .count();
            offset += shared;
            if shared < child.label.len() {
                break;
            }
            node = child;
            if let Some(slot) = node.leaf {
                best = Some((slot, offset));
            }
        }
        best.filter(|(_, matched)| *matched > 0)
    }
}

fn insert_at(node: &mut Node, key: &[u64], slot: SlotId) {
    if key.is_empty() {
        node.leaf = Some(slot);
        return;
    }
    if let Some(idx) = node
        .children
        .iter()
        .position(|child| child.label.first() == key.first())
    {
        let child = &mut node.children[idx];
        let shared = child
            .label
            .iter()
            .zip(key.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if shared < child.label.len() {
            let mut split = Node {
                label: child.label[..shared].to_vec(),
                children: Vec::new(),
                leaf: None,
            };
            child.label = child.label[shared..].to_vec();
            split.children.push(child.clone());
            *child = split;
        }
        insert_at(&mut node.children[idx], &key[shared..], slot);
        return;
    }
    node.children.push(Node {
        label: key.to_vec(),
        children: Vec::new(),
        leaf: Some(slot),
    });
}

fn remove_slot_at(node: &mut Node, slot: SlotId) -> bool {
    if node.leaf == Some(slot) {
        node.leaf = None;
    }
    node.children.retain_mut(|child| {
        remove_slot_at(child, slot);
        child.leaf.is_some() || !child.children.is_empty()
    });
    node.leaf.is_some() || !node.children.is_empty() || node.label.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(chunks: &[u64]) -> PrefixKey {
        PrefixKey {
            chunks: chunks.to_vec(),
        }
    }

    #[test]
    fn finds_longest_prefix_after_split() {
        let mut tree = RadixTree::new();
        tree.insert(&key(&[1, 2, 3]), SlotId(0));
        tree.insert(&key(&[1, 2, 9]), SlotId(1));
        assert_eq!(
            tree.longest_prefix(&key(&[1, 2, 3, 4])),
            Some((SlotId(0), 3))
        );
        tree.remove_slot(SlotId(0));
        assert_eq!(tree.longest_prefix(&key(&[1, 2, 9])), Some((SlotId(1), 3)));
    }
}
