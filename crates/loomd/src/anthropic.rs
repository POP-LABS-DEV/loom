//! Bounded Anthropic `/v1/messages` translation onto OpenAI chat.

use bytes::Bytes;
use serde_json::{Value, json};

pub fn request_to_openai(body: &[u8]) -> Result<(Bytes, bool), String> {
    let value: Value = serde_json::from_slice(body).map_err(|err| err.to_string())?;
    let stream = value
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut messages = Vec::new();
    if let Some(system) = value.get("system") {
        messages.push(json!({
            "role": "system",
            "content": flatten_content(system),
        }));
    }
    if let Some(items) = value.get("messages").and_then(Value::as_array) {
        for item in items {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = item.get("content").map(flatten_content).unwrap_or_default();
            messages.push(json!({ "role": role, "content": content }));
        }
    }
    let mut out = json!({
        "model": value.get("model").cloned().unwrap_or(json!("loom")),
        "messages": messages,
        "stream": stream,
    });
    if let Some(max_tokens) = value.get("max_tokens") {
        out["max_tokens"] = max_tokens.clone();
    }
    if let Some(temp) = value.get("temperature") {
        out["temperature"] = temp.clone();
    }
    let bytes = serde_json::to_vec(&out).map_err(|err| err.to_string())?;
    Ok((Bytes::from(bytes), stream))
}

pub fn response_to_anthropic(body: &[u8], model: &str) -> Bytes {
    let value: Value = serde_json::from_slice(body).unwrap_or(json!({}));
    let text = message_text(&value);
    let input = value
        .pointer("/usage/prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = value
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("msg_loom");
    let out = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{ "type": "text", "text": text }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": input, "output_tokens": output }
    });
    Bytes::from(serde_json::to_vec(&out).unwrap_or_else(|_| b"{}".to_vec()))
}

pub fn openai_sse_to_anthropic(buf: &[u8], model: &str) -> Bytes {
    let text = String::from_utf8_lossy(buf);
    let mut assembled = String::new();
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(data) {
            if let Some(delta) = value
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                assembled.push_str(delta);
            } else if let Some(delta) = value
                .pointer("/choices/0/delta/reasoning_content")
                .and_then(Value::as_str)
            {
                assembled.push_str(delta);
            } else {
                assembled.push_str(&message_text(&value));
            }
        } else if !data.is_empty() {
            assembled.push_str(data);
        }
    }
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_loom",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
        }
    });
    let block = json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": { "type": "text", "text": "" }
    });
    let delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": { "type": "text_delta", "text": assembled }
    });
    let stop_block = json!({ "type": "content_block_stop", "index": 0 });
    let stop = json!({ "type": "message_stop" });
    let mut out = String::new();
    for (event, payload) in [
        ("message_start", start),
        ("content_block_start", block),
        ("content_block_delta", delta),
        ("content_block_stop", stop_block),
        ("message_stop", stop),
    ] {
        out.push_str("event: ");
        out.push_str(event);
        out.push('\n');
        out.push_str("data: ");
        out.push_str(&payload.to_string());
        out.push_str("\n\n");
    }
    Bytes::from(out)
}

fn message_text(value: &Value) -> String {
    let content = value
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("");
    if !content.is_empty() {
        return content.to_string();
    }
    value
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn flatten_content(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                item.get("text")
                    .and_then(Value::as_str)
                    .or_else(|| item.as_str())
            })
            .collect::<Vec<_>>()
            .join(""),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_request_and_response() {
        let (openai, stream) = request_to_openai(
            br#"{"model":"qwen","max_tokens":16,"system":"sys","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert!(!stream);
        let value: Value = serde_json::from_slice(&openai).unwrap();
        assert_eq!(value["messages"][0]["role"], "system");
        assert_eq!(value["messages"][1]["content"], "hi");
        let anthropic = response_to_anthropic(
            br#"{"id":"x","choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#,
            "qwen",
        );
        let value: Value = serde_json::from_slice(&anthropic).unwrap();
        assert_eq!(value["content"][0]["text"], "hello");
        assert_eq!(value["type"], "message");
    }
}
