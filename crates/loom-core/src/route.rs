use crate::config::{Config, RouteConfig, RouteProtocol, SlotClass, WorkerKind};

/// Request attributes used to select a `[[route]]`.
#[derive(Clone, Debug)]
pub struct RouteFacts<'a> {
    pub path: &'a str,
    pub headers: &'a [(&'a str, &'a str)],
    pub model: Option<&'a str>,
    pub max_tokens: Option<u32>,
    pub est_tokens: u32,
}

/// Result of matching a request against the configured route table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RouteDecision {
    pub route_name: String,
    pub target_worker: String,
    pub fallback_worker: Option<String>,
    pub slot_class: Option<SlotClass>,
    pub respect_priority_header: bool,
    pub systemone_classify: bool,
    pub protocol: RouteProtocol,
}

/// First matching non-default route wins. The default route is last.
pub fn match_route(config: &Config, facts: &RouteFacts<'_>) -> Option<RouteDecision> {
    for route in &config.route {
        if route.default {
            continue;
        }
        if route_matches(route, facts) {
            return decision_from(config, route);
        }
    }
    config
        .route
        .iter()
        .find(|route| route.default)
        .and_then(|route| decision_from(config, route))
}

fn route_matches(route: &RouteConfig, facts: &RouteFacts<'_>) -> bool {
    if let Some(path) = route.match_path.as_deref()
        && facts.path != path
    {
        return false;
    }
    if let Some(prefix) = route.match_path_prefix.as_deref()
        && !facts.path.starts_with(prefix)
    {
        return false;
    }
    if let Some(wanted) = route.match_header.as_ref() {
        for (name, value) in wanted {
            let found = facts
                .headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case(name));
            match found {
                Some((_, got)) if got.eq_ignore_ascii_case(value) => {}
                _ => return false,
            }
        }
    }
    if let Some(model) = route.match_model.as_deref()
        && facts.model != Some(model)
    {
        return false;
    }
    if let Some(limit) = route.max_tokens_lte
        && !facts.max_tokens.is_some_and(|n| n <= limit)
    {
        return false;
    }
    if let Some(floor) = route.min_tokens_gte
        && facts.est_tokens < floor
    {
        return false;
    }
    true
}

fn decision_from(config: &Config, route: &RouteConfig) -> Option<RouteDecision> {
    let target = route.target_worker.clone()?;
    let protocol = route.protocol.unwrap_or_else(|| {
        config
            .worker(&target)
            .ok()
            .map(|worker| match worker.kind {
                WorkerKind::FlmSystemoneHttp | WorkerKind::SystemoneHttp => {
                    RouteProtocol::Systemone
                }
                WorkerKind::LlamaServerHttp | WorkerKind::LocalSpecFfi => RouteProtocol::Openai,
            })
            .unwrap_or(RouteProtocol::Openai)
    });
    Some(RouteDecision {
        route_name: route.name.clone(),
        target_worker: target,
        fallback_worker: route.fallback_worker.clone(),
        slot_class: route.slot_class,
        respect_priority_header: route.respect_priority_header.unwrap_or(false),
        systemone_classify: route.systemone_classify.unwrap_or(false),
        protocol,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    fn cfg() -> Config {
        toml::from_str(
            r#"
            [server]
            listen_tcp = "127.0.0.1:8080"

            [[worker]]
            id = "gpu-primary"
            kind = "llama_server_http"
            endpoint = "http://127.0.0.1:8081"

            [[worker]]
            id = "npu-systemone"
            kind = "flm_systemone_http"
            endpoint = "http://127.0.0.1:52625"

            [[worker]]
            id = "gpu-systemone-fallback"
            kind = "systemone_http"
            endpoint = "http://127.0.0.1:8083"

            [[route]]
            name = "systemone-gateway"
            match_path = "/v1/systemone"
            target_worker = "npu-systemone"
            fallback_worker = "gpu-systemone-fallback"

            [[route]]
            name = "eco-subagent"
            match_header = { "X-Loom-Lane" = "eco" }
            max_tokens_lte = 256
            target_worker = "gpu-primary"
            slot_class = "ephemeral"

            [[route]]
            name = "model-alias"
            match_model = "tiny"
            target_worker = "gpu-primary"
            slot_class = "ephemeral"

            [[route]]
            name = "primary-coding"
            default = true
            target_worker = "gpu-primary"
            slot_class = "primary"
            "#,
        )
        .unwrap()
    }

    #[test]
    fn eco_header_selects_ephemeral_route() {
        let config = cfg();
        let headers = [("x-loom-lane", "eco")];
        let decision = match_route(
            &config,
            &RouteFacts {
                path: "/v1/chat/completions",
                headers: &headers,
                model: Some("qwen"),
                max_tokens: Some(16),
                est_tokens: 32,
            },
        )
        .unwrap();
        assert_eq!(decision.route_name, "eco-subagent");
        assert_eq!(decision.slot_class, Some(SlotClass::Ephemeral));
    }

    #[test]
    fn unmatched_chat_uses_default() {
        let config = cfg();
        let decision = match_route(
            &config,
            &RouteFacts {
                path: "/v1/chat/completions",
                headers: &[],
                model: Some("qwen"),
                max_tokens: Some(32),
                est_tokens: 64,
            },
        )
        .unwrap();
        assert_eq!(decision.route_name, "primary-coding");
        assert_eq!(decision.target_worker, "gpu-primary");
    }

    #[test]
    fn systemone_path_selects_npu_worker() {
        let config = cfg();
        let decision = match_route(
            &config,
            &RouteFacts {
                path: "/v1/systemone",
                headers: &[],
                model: None,
                max_tokens: None,
                est_tokens: 0,
            },
        )
        .unwrap();
        assert_eq!(decision.target_worker, "npu-systemone");
        assert_eq!(decision.protocol, RouteProtocol::Systemone);
        assert_eq!(
            decision.fallback_worker.as_deref(),
            Some("gpu-systemone-fallback")
        );
    }

    #[test]
    fn model_alias_matches() {
        let config = cfg();
        let decision = match_route(
            &config,
            &RouteFacts {
                path: "/v1/chat/completions",
                headers: &[],
                model: Some("tiny"),
                max_tokens: Some(8),
                est_tokens: 8,
            },
        )
        .unwrap();
        assert_eq!(decision.route_name, "model-alias");
    }
}
