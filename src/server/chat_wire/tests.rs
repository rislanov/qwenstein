use super::*;
use crate::protocol::{FinishReason, ToolCall, Usage};
use serde_json::json;

const META: CompletionMeta<'static> = CompletionMeta {
    request_id: "chatcmpl-301",
    model: "qwen4-local",
    created: 1_777_000_000,
};
const USAGE: Usage = Usage {
    prompt_tokens: 32,
    completion_tokens: 19,
    total_tokens: 51,
};

fn call() -> ToolCall {
    ToolCall {
        index: 0,
        id: "call_301_0".into(),
        name: "lookup".into(),
        arguments: json!({"name": "São Paulo", "day": 2}),
    }
}

#[test]
fn sse_finishes_choice_then_sends_usage_and_one_done_sentinel() {
    let mut wire = Vec::new();
    let deltas = [
        Delta::Assistant,
        Delta::Reasoning("line one\n🧪".into()),
        Delta::ToolCall(call()),
        Delta::Finished(FinishReason::ToolCalls, USAGE),
    ];
    for delta in deltas {
        META.write_delta(&mut wire, &delta, true).unwrap();
    }
    let wire = String::from_utf8(wire).unwrap();
    let frames: Vec<_> = wire.trim_end().split("\n\n").collect();
    assert_eq!(frames.len(), 6);
    assert_eq!(frames[5], "data: [DONE]");
    let json: Vec<Value> = frames[..5]
        .iter()
        .map(|frame| serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert!(
        json.iter()
            .all(|item| item["id"] == "chatcmpl-301" && item["object"] == "chat.completion.chunk")
    );
    assert_eq!(json[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(
        json[1]["choices"][0]["delta"]["reasoning_content"],
        "line one\n🧪"
    );
    let tool = &json[2]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(tool["index"], 0);
    assert_eq!(tool["id"], "call_301_0");
    assert_eq!(
        tool["function"]["arguments"],
        r#"{"name":"São Paulo","day":2}"#
    );
    assert_eq!(json[3]["choices"][0]["finish_reason"], "tool_calls");
    assert!(json[3]["usage"].is_null());
    assert_eq!(json[4]["choices"], json!([]));
    assert_eq!(json[4]["usage"]["total_tokens"], 51);
    assert_eq!(
        json[4]["usage"]["prompt_tokens_details"]["cached_tokens"],
        0
    );
}

#[test]
fn plain_response_has_the_same_tool_arguments_and_usage() {
    let result = META.response(&ParsedResponse {
        role: "assistant",
        reasoning_content: None,
        content: None,
        tool_calls: vec![call()],
        finish_reason: FinishReason::ToolCalls,
        usage: USAGE,
    });
    assert_eq!(result["object"], "chat.completion");
    assert_eq!(result["choices"][0]["finish_reason"], "tool_calls");
    let message = &result["choices"][0]["message"];
    assert_eq!(message["role"], "assistant");
    assert!(message["content"].is_null());
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        r#"{"name":"São Paulo","day":2}"#
    );
    assert_eq!(result["usage"]["completion_tokens"], 19);
}

#[test]
fn parses_one_greedy_stream_and_rejects_ambiguous_controls() {
    let mut body = json!({"model":"qwen4-local","messages":[{"role":"user","content":"Hi"}],
                         "temperature":0,"stream":true,"stream_options":{"include_usage":true},
                         "reasoning_effort":"off","max_completion_tokens":37});
    let good = ChatRequest::parse(&body, META.model).unwrap();
    assert_eq!(good.messages.len(), 1);
    assert!(good.stream && good.include_usage && good.options.add_generation_prompt);
    assert_eq!(good.max_tokens, 37);
    assert_eq!(good.response_start, ResponseStart::Content);
    body["max_tokens"] = json!(38);
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["max_tokens"] = json!(37);
    body["temperature"] = json!(0.2);
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["temperature"] = json!(0);
    body["reasoning_effort"] = Value::Null;
    body["chat_template_kwargs"] = json!({"enable_thinking": false});
    assert_eq!(
        ChatRequest::parse(&body, META.model)
            .unwrap()
            .response_start,
        ResponseStart::Content
    );
    body["enable_thinking"] = json!(true);
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["enable_thinking"] = json!(false);
    body["n"] = json!(2);
    assert!(ChatRequest::parse(&body, META.model).is_err());
}

#[test]
fn tool_returns_must_match_unique_pending_calls() {
    let call =
        |id| json!({"type":"function", "id":id, "function":{"name":"read","arguments":"{}"}});
    let mut body = json!({
        "model": META.model,
        "tools": [{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],
        "messages": [
            {"role":"user","content":"Read both entries"},
            {"role":"assistant","tool_calls":[call("a"),call("b")]},
            {"role":"tool","tool_call_id":"b","content":"second"},
            {"role":"tool","tool_call_id":"a","content":"first"},
        ],
    });
    assert!(ChatRequest::parse(&body, META.model).is_ok());
    body["messages"][3]["tool_call_id"] = json!("b");
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["messages"][3]["tool_call_id"] = json!("missing");
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["messages"][3]["tool_call_id"] = json!("a");
    body["messages"][3]["content"] = Value::Null;
    assert!(ChatRequest::parse(&body, META.model).is_err());
    body["messages"][3]["content"] = json!("first");
    body["tools"][0]["type"] = json!("web_search");
    assert!(ChatRequest::parse(&body, META.model).is_err());
}
