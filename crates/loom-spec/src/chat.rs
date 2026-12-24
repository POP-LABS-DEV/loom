use crate::error::SpecError;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub stream: bool,
}

#[derive(Deserialize)]
struct RawRequest {
    model: Option<String>,
    messages: Option<Vec<RawMessage>>,
    max_tokens: Option<u32>,
    stream: Option<bool>,
}

#[derive(Deserialize)]
struct RawMessage {
    role: Option<String>,
    content: Option<Value>,
}

pub fn parse_chat_request(body: &[u8]) -> Result<ChatRequest, SpecError> {
    let raw: RawRequest =
        serde_json::from_slice(body).map_err(|err| SpecError::Request(err.to_string()))?;
    let messages = raw
        .messages
        .unwrap_or_default()
        .into_iter()
        .map(|msg| ChatMessage {
            role: msg.role.unwrap_or_else(|| "user".to_string()),
            content: flatten_content(msg.content.as_ref()),
        })
        .collect::<Vec<_>>();
    if messages.is_empty() {
        return Err(SpecError::Request("messages is empty".to_string()));
    }
    Ok(ChatRequest {
        model: raw.model.unwrap_or_else(|| "loom-spec".to_string()),
        messages,
        max_tokens: raw.max_tokens.unwrap_or(128).max(1),
        stream: raw.stream.unwrap_or(false),
    })
}

fn flatten_content(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| part.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

pub fn completion_json(model: &str, content: &str, finish: &str) -> Vec<u8> {
    let body = json!({
        "id": "loom-spec",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": finish
        }]
    });
    serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec())
}

pub fn sse_role_chunk(model: &str) -> Vec<u8> {
    sse_chunk(model, json!({ "role": "assistant" }), None)
}

pub fn sse_content_chunk(model: &str, content: &str) -> Vec<u8> {
    sse_chunk(model, json!({ "content": content }), None)
}

pub fn sse_stop_chunk(model: &str, finish: &str) -> Vec<u8> {
    sse_chunk(model, json!({}), Some(finish))
}

pub fn sse_done() -> Vec<u8> {
    b"data: [DONE]\n\n".to_vec()
}

fn sse_chunk(model: &str, delta: Value, finish: Option<&str>) -> Vec<u8> {
    let body = json!({
        "id": "loom-spec",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish
        }]
    });
    format!("data: {body}\n\n").into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_chat() {
        let req = parse_chat_request(
            br#"{"model":"qwen","stream":true,"max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert!(req.stream);
        assert_eq!(req.max_tokens, 8);
        assert_eq!(req.messages[0].content, "hi");
    }
}
