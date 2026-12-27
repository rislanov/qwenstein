#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn responses_replays_all_visible_reasoning() {
        let request = normalize(AgentApi::Responses, &json!({
            "model":"qwen4-local","store":false,"input":[
                {"type":"message","role":"user","content":"Check."},
                {"type":"reasoning","content":[],"summary":[{"type":"summary_text","text":"Inspect. "}]},
                {"type":"reasoning","content":[{"type":"reasoning_text","text":"Confirm."}],"summary":[]}
            ]
        })).unwrap();
        assert_eq!(
            request.body["messages"][1]["reasoning_content"],
            "Inspect. Confirm."
        );
    }

    #[test]
    fn messages_rejects_unsupported_thinking_and_tool_result_options() {
        let omitted = normalize(
            AgentApi::Messages,
            &json!({
                "model":"qwen4-local","max_tokens":16,
                "thinking":{"type":"adaptive","display":"omitted"},
                "messages":[{"role":"user","content":"Test."}]
            }),
        )
        .unwrap_err();
        assert!(omitted.to_string().contains("thinking.display"));
        let error = normalize(
            AgentApi::Messages,
            &json!({
                "model":"qwen4-local","max_tokens":16,"messages":[
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_a",
                        "is_error":true,"content":"Unavailable."}]}
                ]
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("tool_result.is_error"));
    }

    #[test]
    #[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
    fn agent_requests_normalize_the_same_tool_transcript() {
        let responses = normalize(AgentApi::Responses, &json!({
            "model":"qwen4-local", "store":false, "reasoning":{"effort":"low"},
            "prompt_cache_key":"session-a",
            "input":[
                {"type":"message","role":"system","content":"Use the tool."},
                {"type":"message","role":"user","content":"Check."},
                {"type":"reasoning","summary":[{"type":"summary_text","text":"Inspect."}]},
                {"type":"function_call","call_id":"call_a","name":"check","arguments":"{\"ok\":true}"},
                {"type":"function_call_output","call_id":"call_a","output":"Complete."}
            ]
        })).unwrap();
        let messages = normalize(AgentApi::Messages, &json!({
            "model":"qwen4-local", "max_tokens":256, "thinking":{"type":"enabled","budget_tokens":512},
            "system":[{"type":"text","text":"x-anthropic-billing-header: varies"},
                      {"type":"text","text":"Use the tool.","cache_control":{"type":"ephemeral"}}],
            "messages":[
                {"role":"user","content":"Check."},
                {"role":"assistant","content":[{"type":"thinking","thinking":"Inspect."},
                    {"type":"tool_use","id":"call_a","name":"check","input":{"ok":true}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_a","content":"Complete."}]}
            ]
        })).unwrap();
        assert_eq!(responses.body["messages"], messages.body["messages"]);
        assert_eq!(
            responses.body["reasoning_effort"],
            messages.body["reasoning_effort"]
        );
        assert_eq!(responses.session.as_deref(), Some("session-a"));
        assert!(messages.stripped_billing);
        let chat = json!({"model":"qwen4-local","reasoning_effort":"low","messages":[
            {"role":"system","content":"Use the tool."},
            {"role":"user","content":"Check."},
            {"role":"assistant","content":null,"reasoning_content":"Inspect.","tool_calls":[
                {"type":"function","id":"call_a","function":{"name":"check","arguments":"{\"ok\":true}"}}
            ]},
            {"role":"tool","tool_call_id":"call_a","content":"Complete."}
        ]});
        let tokenizer = crate::protocol::tests::pinned_tokenizer();
        let prompt = |body: &Value| {
            let request = crate::chat_wire::ChatRequest::parse(body, "qwen4-local").unwrap();
            tokenizer
                .encode_chat(request.messages, request.tools, request.options)
                .unwrap()
        };
        assert_eq!(prompt(&chat), prompt(&responses.body));
        assert_eq!(prompt(&chat), prompt(&messages.body));
        let error = normalize(
            AgentApi::Responses,
            &json!({
                "model":"qwen4-local","store":false,"input":"test","previous_response_id":"resp_old"
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("previous_response_id"));
    }

    #[test]
    fn agent_events_keep_tool_boolean_and_close_blocks_in_order() {
        let meta = CompletionMeta {
            request_id: "turn",
            model: "qwen4-local",
            created: 1,
        };
        for api in [AgentApi::Responses, AgentApi::Messages] {
            let normalized = AgentRequest {
                body: Value::Null,
                session: None,
                stripped_billing: false,
                namespaces: BTreeMap::new(),
            };
            let mut events = AgentEvents::new(
                AgentFormat {
                    api,
                    request: &normalized,
                },
                &meta,
                7,
                4,
            );
            let mut bytes = Vec::new();
            for delta in [
                Delta::Assistant,
                Delta::Reasoning("Inspect.".into()),
                Delta::Content("Ready.".into()),
                Delta::ToolCall(ToolCall {
                    index: 0,
                    id: "call_a".into(),
                    name: "check".into(),
                    arguments: json!({"ok":true}),
                }),
                Delta::Finished(
                    FinishReason::ToolCalls,
                    Usage {
                        prompt_tokens: 7,
                        completion_tokens: 4,
                        total_tokens: 11,
                    },
                ),
            ] {
                events.delta(&mut bytes, &delta, 1).unwrap();
            }
            let stream = String::from_utf8(bytes).unwrap();
            let names: Vec<_> = stream
                .lines()
                .filter_map(|line| line.strip_prefix("event: "))
                .collect();
            if api == AgentApi::Responses {
                assert_eq!(
                    names,
                    [
                        "response.created",
                        "response.in_progress",
                        "response.output_item.added",
                        "response.reasoning_text.delta",
                        "response.reasoning_text.done",
                        "response.output_item.done",
                        "response.output_item.added",
                        "response.content_part.added",
                        "response.output_text.delta",
                        "response.output_text.done",
                        "response.content_part.done",
                        "response.output_item.done",
                        "response.output_item.added",
                        "response.function_call_arguments.delta",
                        "response.function_call_arguments.done",
                        "response.output_item.done",
                        "response.completed",
                    ]
                );
                assert_eq!(events.result["output"][2]["arguments"], "{\"ok\":true}");
                assert_eq!(
                    events.result["usage"]["input_tokens_details"]["cached_tokens"],
                    4
                );
            } else {
                assert_eq!(
                    names,
                    [
                        "message_start",
                        "content_block_start",
                        "content_block_delta",
                        "content_block_delta",
                        "content_block_stop",
                        "content_block_start",
                        "content_block_delta",
                        "content_block_stop",
                        "content_block_start",
                        "content_block_delta",
                        "content_block_stop",
                        "message_delta",
                        "message_stop",
                    ]
                );
                assert!(stream.contains("signature_delta"));
                assert_eq!(events.result["content"][2]["input"]["ok"], true);
                assert_eq!(events.result["stop_reason"], "tool_use");
                assert_eq!(events.result["usage"]["cache_read_input_tokens"], 4);
            }
            let mut error = Vec::new();
            events.error(&mut error, "generation stopped").unwrap();
            let error = String::from_utf8(error).unwrap();
            let mut lines = error.lines();
            assert_eq!(lines.next(), Some("event: error"));
            let data: Value =
                serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                    .unwrap();
            if api == AgentApi::Responses {
                assert_eq!(data["message"], "generation stopped");
            } else {
                assert_eq!(data["error"]["message"], "generation stopped");
            }
        }
    }
}
use crate::{
    chat_wire::CompletionMeta,
    protocol::{Delta, FinishReason, ToolCall, Usage},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{self, Write},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentApi {
    Responses,
    Messages,
    CountTokens,
}

#[derive(Debug)]
pub(crate) struct AgentRequest {
    pub body: Value,
    pub session: Option<String>,
    pub stripped_billing: bool,
    pub namespaces: BTreeMap<String, (String, String)>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn fields(value: &Value, scope: &str, supported: &[&str]) -> io::Result<()> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid(format!("{scope} must be an object")))?;
    if let Some(key) = object.keys().find(|key| !supported.contains(&key.as_str())) {
        return Err(invalid(format!("unsupported {scope}.{key}")));
    }
    Ok(())
}

fn text<'a>(value: &'a Value, name: &str) -> io::Result<&'a str> {
    value
        .as_str()
        .ok_or_else(|| invalid(format!("{name} must be text")))
}

fn list<'a>(value: &'a Value, name: &str) -> io::Result<&'a [Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(format!("{name} must be an array")))
}

fn variant<'a>(value: &'a Value, scope: &str) -> io::Result<&'a str> {
    text(&value["type"], &format!("{scope}.type"))
}

fn chat_parts(parts: Vec<&str>) -> Value {
    match parts.as_slice() {
        [] => Value::Null,
        [one] => json!(one),
        _ => Value::Array(
            parts
                .into_iter()
                .map(|text| json!({"type":"text","text":text}))
                .collect(),
        ),
    }
}

fn responses_text(value: &Value) -> io::Result<Value> {
    if value.is_string() {
        return Ok(value.clone());
    }
    let mut parts = Vec::new();
    for part in list(value, "content")? {
        match variant(part, "content")? {
            "input_text" => fields(part, "input_text", &["type", "text"])?,
            "output_text" => {
                fields(
                    part,
                    "output_text",
                    &["type", "text", "annotations", "logprobs"],
                )?;
                for key in ["annotations", "logprobs"] {
                    if let Some(value) = part.get(key)
                        && !list(value, key)?.is_empty()
                    {
                        return Err(invalid(format!("unsupported output_text.{key}")));
                    }
                }
            }
            kind => return Err(invalid(format!("unsupported content type {kind}"))),
        }
        parts.push(text(&part["text"], "content.text")?);
    }
    Ok(chat_parts(parts))
}

fn named_tool(tool: &Value, name: &str, schema: &str) -> Value {
    let mut definition = serde_json::Map::new();
    definition.insert("name".into(), json!(name));
    for (source, target) in [
        ("description", "description"),
        (schema, "parameters"),
        ("strict", "strict"),
    ] {
        if let Some(value) = tool.get(source) {
            definition.insert(target.into(), value.clone());
        }
    }
    json!({"type":"function","function":definition})
}

fn assistant(messages: &mut Vec<Value>) -> &mut Value {
    if messages
        .last()
        .is_none_or(|item| item["role"] != "assistant")
    {
        messages.push(json!({"role":"assistant","content":null}));
    }
    messages.last_mut().unwrap()
}

fn append_call(message: &mut Value, call: Value) {
    if !message["tool_calls"].is_array() {
        message["tool_calls"] = json!([]);
    }
    message["tool_calls"].as_array_mut().unwrap().push(call);
}

fn call(id: &str, name: &str, arguments: &str) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":arguments}})
}

fn tool_result(id: &str, content: Value) -> Value {
    json!({"role":"tool","tool_call_id":id,"content":content})
}

fn responses(request: &Value) -> io::Result<AgentRequest> {
    fields(
        request,
        "responses",
        &[
            "model",
            "input",
            "instructions",
            "max_output_tokens",
            "temperature",
            "top_p",
            "stream",
            "store",
            "reasoning",
            "prompt_cache_key",
            "include",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "client_metadata",
        ],
    )?;
    if request["store"] != false {
        return Err(invalid("store must be false"));
    }
    if let Some(include) = request.get("include") {
        for item in list(include, "include")? {
            if item != "reasoning.encrypted_content" {
                return Err(invalid(format!("unsupported include value {item}")));
            }
        }
    }
    if let Some(metadata) = request.get("client_metadata") {
        fields(
            metadata,
            "client_metadata",
            &[
                "x-codex-window-id",
                "turn_id",
                "root_turn_id",
                "x-codex-turn-metadata",
                "thread_id",
                "x-codex-installation-id",
                "session_id",
            ],
        )?;
    }
    let session = request
        .get("prompt_cache_key")
        .map(|value| text(value, "prompt_cache_key").map(str::to_owned))
        .transpose()?;
    let mut body = json!({"model":request["model"]});
    for key in [
        "stream",
        "temperature",
        "top_p",
        "tool_choice",
        "parallel_tool_calls",
    ] {
        if let Some(value) = request.get(key) {
            body[key] = value.clone();
        }
    }
    if let Some(value) = request.get("max_output_tokens") {
        body["max_tokens"] = value.clone();
    }
    if let Some(reasoning) = request.get("reasoning") {
        fields(reasoning, "reasoning", &["effort", "summary"])?;
        if let Some(summary) = reasoning.get("summary")
            && !matches!(
                summary.as_str(),
                Some("auto" | "concise" | "detailed" | "none")
            )
            && !summary.is_null()
        {
            return Err(invalid("unsupported reasoning.summary"));
        }
        if let Some(effort) = reasoning.get("effort") {
            body["reasoning_effort"] = json!(match text(effort, "reasoning.effort")? {
                "none" | "off" => "off",
                "minimal" | "low" => "low",
                "medium" | "high" => "high",
                "xhigh" => "xhigh",
                _ => return Err(invalid("unsupported reasoning.effort")),
            });
        }
    }
    let mut tools = Vec::new();
    let mut namespaces = BTreeMap::new();
    if let Some(definitions) = request.get("tools") {
        for tool in list(definitions, "tools")? {
            match variant(tool, "tool")? {
                "function" => {
                    fields(
                        tool,
                        "function",
                        &["type", "name", "description", "parameters", "strict"],
                    )?;
                    tools.push(named_tool(
                        tool,
                        text(&tool["name"], "function.name")?,
                        "parameters",
                    ));
                }
                "namespace" => {
                    fields(tool, "namespace", &["type", "name", "description", "tools"])?;
                    let namespace = text(&tool["name"], "namespace.name")?;
                    for inner in list(&tool["tools"], "namespace.tools")? {
                        if variant(inner, "namespace tool")? != "function" {
                            return Err(invalid(format!(
                                "unsupported namespace tool type {}",
                                inner["type"]
                            )));
                        }
                        fields(
                            inner,
                            "function",
                            &["type", "name", "description", "parameters", "strict"],
                        )?;
                        let name = text(&inner["name"], "function.name")?;
                        let qualified = format!("{namespace}__{name}");
                        tools.push(named_tool(inner, &qualified, "parameters"));
                        namespaces.insert(qualified, (namespace.to_owned(), name.to_owned()));
                    }
                }
                kind => return Err(invalid(format!("unsupported tool type {kind}"))),
            }
        }
    }
    let mut messages = Vec::new();
    if let Some(instructions) = request.get("instructions") {
        messages.push(json!({"role":"system","content":text(instructions, "instructions")?}));
    }
    if let Some(input) = request["input"].as_str() {
        messages.push(json!({"role":"user","content":input}));
    } else {
        for item in list(&request["input"], "input")? {
            let kind = match item.get("type") {
                None if item.get("role").is_some() => "message",
                _ => variant(item, "input item")?,
            };
            match kind {
                "message" => {
                    fields(
                        item,
                        "message",
                        &["type", "id", "status", "role", "content", "phase"],
                    )?;
                    let role = text(&item["role"], "message.role")?;
                    let content = responses_text(&item["content"])?;
                    match role {
                        "assistant"
                            if messages.last().is_some_and(|m| {
                                m["role"] == "assistant"
                                    && m["content"].is_null()
                                    && m["tool_calls"].is_null()
                            }) =>
                        {
                            assistant(&mut messages)["content"] = content
                        }
                        "system" | "developer" | "user" | "assistant" => {
                            messages.push(json!({"role":role,"content":content}));
                        }
                        _ => return Err(invalid(format!("unsupported message.role {role}"))),
                    }
                }
                "reasoning" => {
                    fields(
                        item,
                        "reasoning item",
                        &[
                            "type",
                            "id",
                            "status",
                            "summary",
                            "content",
                            "encrypted_content",
                        ],
                    )?;
                    let content = item
                        .get("content")
                        .filter(|value| !value.is_null())
                        .map(|value| list(value, "reasoning.content"))
                        .transpose()?;
                    let (blocks, expected) = if content.is_some_and(|blocks| !blocks.is_empty()) {
                        (&item["content"], "reasoning_text")
                    } else {
                        (&item["summary"], "summary_text")
                    };
                    let mut reasoning = String::new();
                    for block in list(blocks, "reasoning text")? {
                        fields(block, expected, &["type", "text"])?;
                        if variant(block, expected)? != expected {
                            return Err(invalid(format!(
                                "unsupported reasoning block type {}",
                                block["type"]
                            )));
                        }
                        reasoning.push_str(text(&block["text"], expected)?);
                    }
                    if !item["encrypted_content"].is_null() && reasoning.is_empty() {
                        return Err(invalid("unsupported opaque reasoning.encrypted_content"));
                    }
                    let message = assistant(&mut messages);
                    let mut visible = message["reasoning_content"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    visible.push_str(&reasoning);
                    message["reasoning_content"] = json!(visible);
                }
                "function_call" => {
                    fields(
                        item,
                        kind,
                        &[
                            "type",
                            "id",
                            "status",
                            "call_id",
                            "name",
                            "arguments",
                            "namespace",
                        ],
                    )?;
                    let name = text(&item["name"], "function_call.name")?;
                    let qualified;
                    let name =
                        if let Some(namespace) = item.get("namespace").filter(|v| !v.is_null()) {
                            qualified =
                                format!("{}__{name}", text(namespace, "function_call.namespace")?);
                            if !namespaces.contains_key(&qualified) {
                                return Err(invalid("unknown function_call.namespace and name"));
                            }
                            &qualified
                        } else {
                            name
                        };
                    append_call(
                        assistant(&mut messages),
                        call(
                            text(&item["call_id"], "function_call.call_id")?,
                            name,
                            text(&item["arguments"], "function_call.arguments")?,
                        ),
                    );
                }
                "function_call_output" => {
                    fields(item, kind, &["type", "id", "status", "call_id", "output"])?;
                    messages.push(tool_result(
                        text(&item["call_id"], "function_call_output.call_id")?,
                        responses_text(&item["output"])?,
                    ));
                }
                _ => return Err(invalid(format!("unsupported input type {kind}"))),
            }
        }
    }
    body["messages"] = json!(messages);
    body["tools"] = json!(tools);
    Ok(AgentRequest {
        body,
        session,
        stripped_billing: false,
        namespaces,
    })
}

fn claude_text(value: &Value) -> io::Result<&str> {
    fields(value, "text block", &["type", "text", "cache_control"])?;
    if variant(value, "text block")? != "text" {
        return Err(invalid(format!(
            "unsupported text block type {}",
            value["type"]
        )));
    }
    text(&value["text"], "text block.text")
}

fn messages(request: &Value, count_only: bool) -> io::Result<AgentRequest> {
    fields(
        request,
        "messages",
        &[
            "model",
            "messages",
            "system",
            "max_tokens",
            "stream",
            "temperature",
            "top_p",
            "tool_choice",
            "tools",
            "thinking",
            "metadata",
            "cache_control",
            "output_config",
        ],
    )?;
    if !count_only && request["max_tokens"].is_null() {
        return Err(invalid("max_tokens is required"));
    }
    if let Some(metadata) = request.get("metadata") {
        fields(metadata, "metadata", &["user_id"])?;
    }
    let mut body = json!({"model":request["model"]});
    for key in ["max_tokens", "temperature", "top_p", "stream"] {
        if let Some(value) = request.get(key) {
            body[key] = value.clone();
        }
    }
    if let Some(choice) = request.get("tool_choice") {
        fields(
            choice,
            "tool_choice",
            &["type", "disable_parallel_tool_use"],
        )?;
        if choice["type"] != "auto" || choice["disable_parallel_tool_use"] == true {
            return Err(invalid("unsupported tool_choice"));
        }
    }
    if let Some(thinking) = request.get("thinking") {
        fields(thinking, "thinking", &["type", "budget_tokens", "display"])?;
        if thinking
            .get("display")
            .is_some_and(|value| value != "summarized")
        {
            return Err(invalid("unsupported thinking.display"));
        }
        body["reasoning_effort"] = json!(match variant(thinking, "thinking")? {
            "disabled" => "off",
            "adaptive" => "high",
            "enabled" => match thinking["budget_tokens"].as_u64() {
                Some(1..=2048) => "low",
                Some(2049..=8192) => "high",
                Some(8193..) => "xhigh",
                _ => return Err(invalid("thinking.budget_tokens must be a positive integer")),
            },
            kind => return Err(invalid(format!("unsupported thinking.type {kind}"))),
        });
    }
    if let Some(config) = request.get("output_config") {
        fields(config, "output_config", &["effort"])?;
        if body["reasoning_effort"] != "off" {
            body["reasoning_effort"] =
                json!(match text(&config["effort"], "output_config.effort")? {
                    "low" => "low",
                    "medium" | "high" => "high",
                    "xhigh" | "max" => "xhigh",
                    _ => return Err(invalid("unsupported output_config.effort")),
                });
        }
    }
    let mut normalized = Vec::new();
    let mut stripped_billing = false;
    if let Some(system) = request.get("system") {
        let mut parts = if let Some(value) = system.as_str() {
            vec![value]
        } else {
            list(system, "system")?
                .iter()
                .map(claude_text)
                .collect::<io::Result<Vec<_>>>()?
        };
        if system.is_array()
            && parts
                .first()
                .is_some_and(|part| part.starts_with("x-anthropic-billing-header:"))
        {
            parts.remove(0);
            stripped_billing = true;
        }
        if !parts.is_empty() {
            normalized.push(json!({"role":"system","content":chat_parts(parts)}));
        }
    }
    for message in list(&request["messages"], "messages")? {
        fields(message, "message", &["role", "content"])?;
        let role = text(&message["role"], "message.role")?;
        if !matches!(role, "assistant" | "user") {
            return Err(invalid(format!("unsupported message.role {role}")));
        }
        if let Some(value) = message["content"].as_str() {
            normalized.push(json!({"role":role,"content":value}));
            continue;
        }
        let mut parts = Vec::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        for block in list(&message["content"], "message.content")? {
            let kind = variant(block, "content block")?;
            match (role, kind) {
                (_, "text") => parts.push(claude_text(block)?),
                ("assistant", "thinking") => {
                    fields(
                        block,
                        kind,
                        &["type", "thinking", "signature", "cache_control"],
                    )?;
                    reasoning.push_str(text(&block["thinking"], "thinking.thinking")?);
                }
                ("assistant", "tool_use") => {
                    fields(
                        block,
                        kind,
                        &["type", "id", "name", "input", "cache_control"],
                    )?;
                    if !block["input"].is_object() {
                        return Err(invalid("tool_use.input must be an object"));
                    }
                    calls.push(call(
                        text(&block["id"], "tool_use.id")?,
                        text(&block["name"], "tool_use.name")?,
                        &block["input"].to_string(),
                    ));
                }
                ("user", "tool_result") => {
                    fields(
                        block,
                        kind,
                        &[
                            "type",
                            "tool_use_id",
                            "content",
                            "is_error",
                            "cache_control",
                        ],
                    )?;
                    if block.get("is_error").is_some_and(|value| value != false) {
                        return Err(invalid("unsupported tool_result.is_error"));
                    }
                    let content = if block["content"].is_string() {
                        block["content"].clone()
                    } else {
                        let text = list(&block["content"], "tool_result.content")?
                            .iter()
                            .map(claude_text)
                            .collect::<io::Result<Vec<_>>>()?;
                        chat_parts(text)
                    };
                    normalized.push(tool_result(
                        text(&block["tool_use_id"], "tool_result.tool_use_id")?,
                        content,
                    ));
                }
                _ => return Err(invalid(format!("unsupported {role} content type {kind}"))),
            }
        }
        if role == "assistant" || !parts.is_empty() {
            let mut item = json!({"role":role,"content":chat_parts(parts)});
            if !reasoning.is_empty() {
                item["reasoning_content"] = json!(reasoning);
            }
            if !calls.is_empty() {
                item["tool_calls"] = json!(calls);
            }
            normalized.push(item);
        }
    }
    body["messages"] = json!(normalized);
    let tools = request
        .get("tools")
        .map(|value| {
            list(value, "tools")?
                .iter()
                .map(|tool| {
                    fields(
                        tool,
                        "tool",
                        &[
                            "type",
                            "name",
                            "description",
                            "input_schema",
                            "cache_control",
                            "strict",
                        ],
                    )?;
                    if let Some(kind) = tool.get("type")
                        && kind != "custom"
                    {
                        return Err(invalid(format!("unsupported tool type {kind}")));
                    }
                    if !tool["input_schema"].is_object() {
                        return Err(invalid("tool.input_schema must be an object"));
                    }
                    Ok(named_tool(
                        tool,
                        text(&tool["name"], "tool.name")?,
                        "input_schema",
                    ))
                })
                .collect::<io::Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_default();
    body["tools"] = json!(tools);
    Ok(AgentRequest {
        body,
        session: None,
        stripped_billing,
        namespaces: BTreeMap::new(),
    })
}

pub(crate) fn normalize(api: AgentApi, body: &Value) -> io::Result<AgentRequest> {
    match api {
        AgentApi::Responses => responses(body),
        AgentApi::Messages | AgentApi::CountTokens => messages(body, api == AgentApi::CountTokens),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AgentFormat<'a> {
    pub api: AgentApi,
    pub request: &'a AgentRequest,
}

pub(crate) struct AgentEvents<'a> {
    format: AgentFormat<'a>,
    id: String,
    meta: &'a CompletionMeta<'a>,
    prompt: usize,
    cached: usize,
    index: usize,
    sequence: usize,
    items: Vec<Value>,
    text: Option<(bool, String)>,
    pub result: Value,
}

// A stable local marker for the Messages thinking event shape.
const LOCAL_THINK_SIGNATURE: &str = "cXdlbnN0ZWluLWxvY2Fs";

impl<'a> AgentEvents<'a> {
    pub(crate) fn new(
        format: AgentFormat<'a>,
        meta: &'a CompletionMeta<'a>,
        prompt: usize,
        cached: usize,
    ) -> Self {
        let prefix = if format.api == AgentApi::Responses {
            "resp"
        } else {
            "msg"
        };
        Self {
            format,
            meta,
            prompt,
            cached,
            id: format!("{prefix}_{}", meta.request_id),
            index: 0,
            sequence: 0,
            items: Vec::new(),
            text: None,
            result: Value::Null,
        }
    }

    fn responses(&self) -> bool {
        self.format.api == AgentApi::Responses
    }

    fn item_id(&self, prefix: &str) -> String {
        format!("{prefix}_{}_{}", self.meta.request_id, self.index)
    }

    fn emit(&mut self, out: &mut impl Write, event: &str, mut body: Value) -> io::Result<()> {
        body["type"] = json!(event);
        if self.responses() {
            body["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
        write!(out, "event: {event}\ndata: {body}\n\n")
    }

    fn object(&self, finish: Option<(FinishReason, Usage)>) -> Value {
        if self.responses() {
            let (status, incomplete) = match finish {
                None => ("in_progress", Value::Null),
                Some((FinishReason::Length, _)) => {
                    ("incomplete", json!({"reason":"max_output_tokens"}))
                }
                Some(_) => ("completed", Value::Null),
            };
            let usage = finish.map(|(_, usage)| json!({
                "input_tokens":usage.prompt_tokens, "input_tokens_details":{"cached_tokens":self.cached},
                "output_tokens":usage.completion_tokens, "output_tokens_details":{"reasoning_tokens":0},
                "total_tokens":usage.total_tokens,
            }));
            json!({
                "id":self.id,"object":"response","created_at":self.meta.created,"model":self.meta.model,
                "status":status,"output":self.items,"usage":usage,"error":null,"incomplete_details":incomplete,
            })
        } else {
            let stop = finish.map(|(reason, _)| match reason {
                FinishReason::Stop => "end_turn",
                FinishReason::ToolCalls => "tool_use",
                FinishReason::Length => "max_tokens",
            });
            json!({
                "id":self.id,"type":"message","role":"assistant","model":self.meta.model,"content":self.items,
                "stop_reason":stop,"stop_sequence":null,
                "usage":{"input_tokens":self.prompt.saturating_sub(self.cached),
                         "output_tokens":finish.map_or(0, |(_, usage)| usage.completion_tokens),
                         "cache_read_input_tokens":self.cached,"cache_creation_input_tokens":0},
            })
        }
    }

    fn responses_text_item(&self, reasoning: bool, status: &str, text: Option<&str>) -> Value {
        if reasoning {
            let content = text.map_or_else(Vec::new, |text| {
                vec![json!({"type":"reasoning_text","text":text})]
            });
            json!({"id":self.item_id("rs"),"type":"reasoning","status":status,"content":content,"summary":[]})
        } else {
            let content = text.map_or_else(Vec::new, |text| vec![Self::output_text(text)]);
            json!({"id":self.item_id("msg"),"type":"message","role":"assistant","status":status,"content":content})
        }
    }

    fn output_text(text: &str) -> Value {
        json!({"type":"output_text","text":text,"annotations":[],"logprobs":[]})
    }

    fn claude_text_block(reasoning: bool, text: &str) -> Value {
        if reasoning {
            json!({"type":"thinking","thinking":text,"signature":""})
        } else {
            json!({"type":"text","text":text})
        }
    }

    fn begin_text(&mut self, out: &mut impl Write, reasoning: bool) -> io::Result<()> {
        let index = self.index;
        self.text = Some((reasoning, String::new()));
        if self.responses() {
            let item = self.responses_text_item(reasoning, "in_progress", None);
            self.emit(
                out,
                "response.output_item.added",
                json!({"output_index":index,"item":item}),
            )?;
            if !reasoning {
                self.emit(out, "response.content_part.added", json!({
                    "item_id":item["id"],"output_index":index,"content_index":0,"part":Self::output_text(""),
                }))?;
            }
        } else {
            self.emit(
                out,
                "content_block_start",
                json!({
                    "index":index,"content_block":Self::claude_text_block(reasoning, ""),
                }),
            )?;
        }
        Ok(())
    }

    fn end_text(&mut self, out: &mut impl Write) -> io::Result<()> {
        let Some((reasoning, text)) = self.text.take() else {
            return Ok(());
        };
        let index = self.index;
        if self.responses() {
            let item = self.responses_text_item(reasoning, "completed", Some(&text));
            let mut done =
                json!({"item_id":item["id"],"output_index":index,"content_index":0,"text":text});
            if reasoning {
                self.emit(out, "response.reasoning_text.done", done)?;
            } else {
                done["logprobs"] = json!([]);
                self.emit(out, "response.output_text.done", done)?;
                self.emit(out, "response.content_part.done", json!({
                    "item_id":item["id"],"output_index":index,"content_index":0,"part":item["content"][0],
                }))?;
            }
            self.emit(
                out,
                "response.output_item.done",
                json!({"output_index":index,"item":item}),
            )?;
            self.items.push(item);
        } else {
            let mut block = Self::claude_text_block(reasoning, &text);
            if reasoning {
                block["signature"] = json!(LOCAL_THINK_SIGNATURE);
                self.emit(out, "content_block_delta", json!({
                    "index":index,"delta":{"type":"signature_delta","signature":LOCAL_THINK_SIGNATURE},
                }))?;
            }
            self.emit(out, "content_block_stop", json!({"index":index}))?;
            self.items.push(block);
        }
        self.index += 1;
        Ok(())
    }

    fn text_delta(&mut self, out: &mut impl Write, reasoning: bool, text: &str) -> io::Result<()> {
        if self
            .text
            .as_ref()
            .is_some_and(|(current, _)| *current != reasoning)
        {
            self.end_text(out)?;
        }
        if self.text.is_none() {
            self.begin_text(out, reasoning)?;
        }
        if text.is_empty() {
            return Ok(());
        }
        self.text.as_mut().unwrap().1.push_str(text);
        let index = self.index;
        if self.responses() {
            if reasoning {
                self.emit(out, "response.reasoning_text.delta", json!({
                    "item_id":self.item_id("rs"),"output_index":index,"content_index":0,"delta":text,
                }))
            } else {
                self.emit(
                    out,
                    "response.output_text.delta",
                    json!({
                        "item_id":self.item_id("msg"),"output_index":index,"content_index":0,
                        "delta":text,"logprobs":[],
                    }),
                )
            }
        } else {
            let delta = if reasoning {
                json!({"type":"thinking_delta","thinking":text})
            } else {
                json!({"type":"text_delta","text":text})
            };
            self.emit(
                out,
                "content_block_delta",
                json!({"index":index,"delta":delta}),
            )
        }
    }

    fn tool(&mut self, out: &mut impl Write, call: &ToolCall) -> io::Result<()> {
        self.end_text(out)?;
        let index = self.index;
        let arguments = call.arguments.to_string();
        if self.responses() {
            let mut item = json!({
                "id":self.item_id("fc"),"type":"function_call","call_id":call.id,
                "name":call.name,"status":"in_progress","arguments":"",
            });
            if let Some((namespace, name)) = self.format.request.namespaces.get(&call.name) {
                item["namespace"] = json!(namespace);
                item["name"] = json!(name);
            }
            self.emit(
                out,
                "response.output_item.added",
                json!({"output_index":index,"item":item}),
            )?;
            self.emit(
                out,
                "response.function_call_arguments.delta",
                json!({
                    "output_index":index,"item_id":item["id"],"delta":arguments,
                }),
            )?;
            self.emit(out, "response.function_call_arguments.done", json!({
                "output_index":index,"item_id":item["id"],"arguments":arguments,"name":item["name"],
            }))?;
            item["arguments"] = json!(arguments);
            item["status"] = json!("completed");
            self.emit(
                out,
                "response.output_item.done",
                json!({"output_index":index,"item":item}),
            )?;
            self.items.push(item);
        } else {
            let mut block = json!({"type":"tool_use","id":call.id,"name":call.name,"input":{}});
            self.emit(
                out,
                "content_block_start",
                json!({"index":index,"content_block":block}),
            )?;
            self.emit(
                out,
                "content_block_delta",
                json!({
                    "index":index,"delta":{"type":"input_json_delta","partial_json":arguments},
                }),
            )?;
            self.emit(out, "content_block_stop", json!({"index":index}))?;
            block["input"] = call.arguments.clone();
            self.items.push(block);
        }
        self.index += 1;
        Ok(())
    }

    pub(crate) fn error(&mut self, out: &mut impl Write, message: &str) -> io::Result<()> {
        let body = if self.responses() {
            json!({"code":"server_error","message":message,"param":null})
        } else {
            json!({"error":{"type":"api_error","message":message}})
        };
        self.emit(out, "error", body)
    }

    pub(crate) fn delta(
        &mut self,
        out: &mut impl Write,
        delta: &Delta,
        reasoning_ids: usize,
    ) -> io::Result<()> {
        match delta {
            Delta::Assistant => {
                let object = self.object(None);
                if self.responses() {
                    self.emit(out, "response.created", json!({"response":object}))?;
                    self.emit(out, "response.in_progress", json!({"response":object}))
                } else {
                    self.emit(out, "message_start", json!({"message":object}))
                }
            }
            Delta::Reasoning(text) => self.text_delta(out, true, text),
            Delta::Content(text) => self.text_delta(out, false, text),
            Delta::ToolCall(call) => self.tool(out, call),
            Delta::Finished(reason, usage) => {
                self.end_text(out)?;
                self.result = self.object(Some((*reason, *usage)));
                if self.responses() {
                    self.result["usage"]["output_tokens_details"]["reasoning_tokens"] =
                        json!(reasoning_ids);
                    let event = if *reason == FinishReason::Length {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    self.emit(out, event, json!({"response":self.result}))
                } else {
                    self.emit(
                        out,
                        "message_delta",
                        json!({
                            "delta":{"stop_reason":self.result["stop_reason"],"stop_sequence":null},
                            "usage":self.result["usage"],
                        }),
                    )?;
                    self.emit(out, "message_stop", json!({}))
                }
            }
        }
    }
}
