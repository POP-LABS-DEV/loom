//! Bounded Anthropic `/v1/messages` translation onto OpenAI chat.

use bytes::Bytes;
use serde_json::{Value, json};
use std::collections::HashMap;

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
            "content": flatten_text(system),
        }));
    }
    if let Some(items) = value.get("messages").and_then(Value::as_array) {
        for item in items {
            push_openai_messages(&mut messages, item);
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
    if let Some(tools) = value.get("tools").and_then(Value::as_array) {
        out["tools"] = Value::Array(tools.iter().map(anthropic_tool_to_openai).collect());
    }
    if let Some(choice) = value.get("tool_choice") {
        out["tool_choice"] = anthropic_tool_choice_to_openai(choice);
    }
    let bytes = serde_json::to_vec(&out).map_err(|err| err.to_string())?;
    Ok((Bytes::from(bytes), stream))
}

pub fn response_to_anthropic(body: &[u8], model: &str) -> Bytes {
    let value: Value = serde_json::from_slice(body).unwrap_or(json!({}));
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
    let finish = value
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let mut content = Vec::new();
    let text = message_text(&value);
    if !text.is_empty() {
        content.push(json!({ "type": "text", "text": text }));
    }
    if let Some(calls) = value
        .pointer("/choices/0/message/tool_calls")
        .and_then(Value::as_array)
    {
        for call in calls {
            content.push(openai_tool_call_to_anthropic(call));
        }
    }
    if content.is_empty() {
        content.push(json!({ "type": "text", "text": "" }));
    }
    let stop_reason = if content.iter().any(|block| block["type"] == "tool_use") {
        "tool_use"
    } else {
        map_stop_reason(finish)
    };
    let out = json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "usage": { "input_tokens": input, "output_tokens": output }
    });
    Bytes::from(serde_json::to_vec(&out).unwrap_or_else(|_| b"{}".to_vec()))
}

/// Incremental OpenAI SSE → Anthropic event translator.
pub struct AnthropicSseTranslator {
    model: String,
    buf: Vec<u8>,
    started: bool,
    next_index: u32,
    text_index: Option<u32>,
    tools: HashMap<u32, ToolStream>,
    stop_reason: &'static str,
    finished: bool,
}

struct ToolStream {
    index: u32,
    id: String,
    name: String,
    started: bool,
}

impl AnthropicSseTranslator {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            buf: Vec::new(),
            started: false,
            next_index: 0,
            text_index: None,
            tools: HashMap::new(),
            stop_reason: "end_turn",
            finished: false,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) -> Vec<u8> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(event) = take_sse_event(&mut self.buf) {
            self.consume_event(&event, &mut out);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let leftover = String::from_utf8_lossy(&self.buf).into_owned();
            self.buf.clear();
            if !leftover.trim().is_empty() {
                self.consume_event(&leftover, &mut out);
            }
        }
        self.close_open_blocks(&mut out);
        if !self.finished {
            self.ensure_started(&mut out);
            push_event(
                &mut out,
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": self.stop_reason, "stop_sequence": null },
                    "usage": { "output_tokens": 0 }
                }),
            );
            push_event(&mut out, "message_stop", json!({ "type": "message_stop" }));
            self.finished = true;
        }
        out
    }

    fn consume_event(&mut self, event: &str, out: &mut Vec<u8>) {
        for line in event.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                if data == "[DONE]" {
                    self.close_open_blocks(out);
                }
                continue;
            }
            let Ok(value) = serde_json::from_str::<Value>(data) else {
                if !data.is_empty() {
                    self.emit_text(data, out);
                }
                continue;
            };
            if let Some(reason) = value
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                .filter(|reason| !reason.is_empty() && *reason != "null")
            {
                self.stop_reason = map_stop_reason(reason);
            }
            if let Some(delta) = value
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                self.emit_text(delta, out);
            } else if let Some(delta) = value
                .pointer("/choices/0/delta/reasoning_content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                self.emit_text(delta, out);
            }
            if let Some(calls) = value
                .pointer("/choices/0/delta/tool_calls")
                .and_then(Value::as_array)
            {
                for call in calls {
                    self.emit_tool_delta(call, out);
                }
            } else if value.pointer("/choices/0/message").is_some() {
                let text = message_text(&value);
                if !text.is_empty() {
                    self.emit_text(&text, out);
                }
                if let Some(calls) = value
                    .pointer("/choices/0/message/tool_calls")
                    .and_then(Value::as_array)
                {
                    for call in calls {
                        self.emit_tool_delta(call, out);
                    }
                }
            }
        }
    }

    fn emit_text(&mut self, text: &str, out: &mut Vec<u8>) {
        self.ensure_started(out);
        if self.text_index.is_none() {
            let index = self.next_index;
            self.next_index += 1;
            self.text_index = Some(index);
            push_event(
                out,
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": { "type": "text", "text": "" }
                }),
            );
        }
        let index = self.text_index.unwrap_or(0);
        push_event(
            out,
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": { "type": "text_delta", "text": text }
            }),
        );
    }

    fn emit_tool_delta(&mut self, call: &Value, out: &mut Vec<u8>) {
        self.ensure_started(out);
        if let Some(index) = self.text_index.take() {
            push_event(
                out,
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            );
        }
        let tool_index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
        {
            let entry = self.tools.entry(tool_index).or_insert_with(|| ToolStream {
                index: 0,
                id: String::new(),
                name: String::new(),
                started: false,
            });
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                entry.id = id.to_string();
            }
            if let Some(name) = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
            {
                entry.name = name.to_string();
            }
        }
        let (started, name, id) = {
            let entry = self.tools.get(&tool_index).expect("tool stream");
            (entry.started, entry.name.clone(), entry.id.clone())
        };
        if !started && !name.is_empty() {
            let index = self.next_index;
            self.next_index += 1;
            let id = if id.is_empty() {
                format!("toolu_{tool_index}")
            } else {
                id
            };
            if let Some(entry) = self.tools.get_mut(&tool_index) {
                entry.index = index;
                entry.started = true;
                entry.id = id.clone();
            }
            push_event(
                out,
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": {}
                    }
                }),
            );
        }
        let (started, index) = {
            let entry = self.tools.get(&tool_index).expect("tool stream");
            (entry.started, entry.index)
        };
        if let Some(args) = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .filter(|args| !args.is_empty())
            && started
        {
            push_event(
                out,
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": index,
                    "delta": { "type": "input_json_delta", "partial_json": args }
                }),
            );
        }
        if started {
            self.stop_reason = "tool_use";
        }
    }

    fn ensure_started(&mut self, out: &mut Vec<u8>) {
        if self.started {
            return;
        }
        self.started = true;
        push_event(
            out,
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_loom",
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                }
            }),
        );
    }

    fn close_open_blocks(&mut self, out: &mut Vec<u8>) {
        if let Some(index) = self.text_index.take() {
            self.ensure_started(out);
            push_event(
                out,
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            );
        }
        let mut open: Vec<u32> = self
            .tools
            .values()
            .filter(|tool| tool.started)
            .map(|tool| tool.index)
            .collect();
        open.sort_unstable();
        for index in open {
            push_event(
                out,
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            );
        }
        for tool in self.tools.values_mut() {
            tool.started = false;
        }
    }
}

fn take_sse_event(buf: &mut Vec<u8>) -> Option<String> {
    let pos = buf.windows(2).position(|window| window == b"\n\n")?;
    let event = String::from_utf8_lossy(&buf[..pos]).into_owned();
    buf.drain(..pos + 2);
    Some(event)
}

fn push_event(out: &mut Vec<u8>, event: &str, payload: Value) {
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(event.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    out.extend_from_slice(payload.to_string().as_bytes());
    out.extend_from_slice(b"\n\n");
}

fn push_openai_messages(messages: &mut Vec<Value>, item: &Value) {
    let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
    let content = item.get("content");
    if let Some(Value::Array(blocks)) = content {
        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        for block in blocks {
            match block.get("type").and_then(Value::as_str).unwrap_or("text") {
                "tool_use" => {
                    let args = block.get("input").cloned().unwrap_or(json!({}));
                    tool_calls.push(json!({
                        "id": block.get("id").cloned().unwrap_or(json!("toolu_loom")),
                        "type": "function",
                        "function": {
                            "name": block.get("name").cloned().unwrap_or(json!("tool")),
                            "arguments": args.to_string(),
                        }
                    }));
                }
                "tool_result" => {
                    if !text_parts.is_empty() {
                        messages.push(json!({
                            "role": role,
                            "content": text_parts.join(""),
                        }));
                        text_parts.clear();
                    }
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id").cloned().unwrap_or(json!("")),
                        "content": flatten_text(block.get("content").unwrap_or(&json!(""))),
                    }));
                }
                _ => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        text_parts.push(text.to_string());
                    } else if let Some(text) = block.as_str() {
                        text_parts.push(text.to_string());
                    }
                }
            }
        }
        if !tool_calls.is_empty() {
            messages.push(json!({
                "role": "assistant",
                "content": if text_parts.is_empty() {
                    Value::Null
                } else {
                    json!(text_parts.join(""))
                },
                "tool_calls": tool_calls,
            }));
        } else if !text_parts.is_empty() || role != "user" {
            messages.push(json!({
                "role": role,
                "content": text_parts.join(""),
            }));
        }
        return;
    }
    messages.push(json!({
        "role": role,
        "content": content.map(flatten_text).unwrap_or_default(),
    }));
}

fn anthropic_tool_to_openai(tool: &Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": tool.get("name").cloned().unwrap_or(json!("tool")),
            "description": tool.get("description").cloned().unwrap_or(json!("")),
            "parameters": tool.get("input_schema").cloned().unwrap_or(json!({"type":"object"})),
        }
    })
}

fn anthropic_tool_choice_to_openai(choice: &Value) -> Value {
    if let Some(text) = choice.as_str() {
        return match text {
            "any" => json!("required"),
            other => json!(other),
        };
    }
    match choice.get("type").and_then(Value::as_str).unwrap_or("auto") {
        "any" => json!("required"),
        "none" => json!("none"),
        "tool" => json!({
            "type": "function",
            "function": { "name": choice.get("name").cloned().unwrap_or(json!("")) }
        }),
        _ => json!("auto"),
    }
}

fn openai_tool_call_to_anthropic(call: &Value) -> Value {
    let args = call
        .pointer("/function/arguments")
        .cloned()
        .unwrap_or(json!("{}"));
    let input = match args {
        Value::String(text) => serde_json::from_str(&text).unwrap_or(json!({})),
        other => other,
    };
    json!({
        "type": "tool_use",
        "id": call.get("id").cloned().unwrap_or(json!("toolu_loom")),
        "name": call.pointer("/function/name").cloned().unwrap_or(json!("tool")),
        "input": input,
    })
}

fn map_stop_reason(reason: &str) -> &'static str {
    match reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        "stop" | "end_turn" => "end_turn",
        _ => "end_turn",
    }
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

fn flatten_text(value: &Value) -> String {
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

    #[test]
    fn translates_tools_in_both_directions() {
        let (openai, _) = request_to_openai(
            br#"{
                "model":"qwen",
                "max_tokens":16,
                "tools":[{"name":"lookup","description":"find","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}],
                "tool_choice":{"type":"auto"},
                "messages":[
                    {"role":"user","content":"find loom"},
                    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"lookup","input":{"q":"loom"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"found"}]}
                ]
            }"#,
        )
        .unwrap();
        let value: Value = serde_json::from_slice(&openai).unwrap();
        assert_eq!(value["tools"][0]["function"]["name"], "lookup");
        assert_eq!(value["tool_choice"], "auto");
        assert_eq!(value["messages"][1]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(value["messages"][2]["role"], "tool");
        assert_eq!(value["messages"][2]["tool_call_id"], "toolu_1");
        let anthropic = response_to_anthropic(
            br#"{"id":"x","choices":[{"finish_reason":"tool_calls","message":{"content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"loom\"}"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#,
            "qwen",
        );
        let value: Value = serde_json::from_slice(&anthropic).unwrap();
        assert_eq!(value["content"][0]["type"], "tool_use");
        assert_eq!(value["content"][0]["name"], "lookup");
        assert_eq!(value["content"][0]["input"]["q"], "loom");
        assert_eq!(value["stop_reason"], "tool_use");
    }

    #[test]
    fn streams_tokens_before_upstream_finishes() {
        let mut translator = AnthropicSseTranslator::new("qwen");
        let first = translator.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n");
        let first = String::from_utf8(first).unwrap();
        assert!(first.contains("message_start"), "{first}");
        assert!(first.contains("text_delta"), "{first}");
        assert!(first.contains("Hel"), "{first}");
        assert!(!first.contains("message_stop"), "{first}");
        let second = translator.push(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",
        );
        let second = String::from_utf8(second).unwrap();
        assert!(second.contains("lo"), "{second}");
        let end = String::from_utf8(translator.finish()).unwrap();
        assert!(end.contains("message_stop"), "{end}");
        let mut batch = AnthropicSseTranslator::new("qwen");
        let mut assembled = batch
            .push(b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: [DONE]\n\n");
        assembled.extend(batch.finish());
        let assembled = String::from_utf8(assembled).unwrap();
        assert!(assembled.contains("Hi"), "{assembled}");
        assert!(assembled.contains("message_stop"), "{assembled}");
    }
}
