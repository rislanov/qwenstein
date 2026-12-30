//! Synthetic generation → response parser → client echo → next rendered history.
use super::*;
use crate::chat_wire::{ChatRequest, CompletionMeta};
use serde_json::json;

const MODEL: &str = "qwen4-local";

fn render(tokenizer: &Tokenizer, body: &Value) -> Vec<u32> {
    let request = ChatRequest::parse(body, MODEL).unwrap();
    tokenizer
        .encode_chat(request.messages, request.tools, request.options)
        .unwrap()
}

fn streamed_message(meta: &CompletionMeta, deltas: &[Delta]) -> Value {
    let mut wire = Vec::new();
    for delta in deltas {
        meta.write_delta(&mut wire, delta, true).unwrap();
    }
    let wire = String::from_utf8(wire).unwrap();
    let mut calls = Vec::new();
    for line in wire
        .strip_suffix("data: [DONE]\n\n")
        .unwrap()
        .split("\n\n")
        .filter(|s| !s.is_empty())
    {
        let chunk: Value = serde_json::from_str(line.strip_prefix("data: ").unwrap()).unwrap();
        let delta = &chunk["choices"][0]["delta"];
        assert!(delta["content"].is_null() && delta["reasoning_content"].is_null());
        if let Some(parts) = delta["tool_calls"].as_array() {
            for part in parts {
                let mut call = part.as_object().unwrap().clone();
                assert_eq!(call.remove("index"), Some(json!(calls.len())));
                calls.push(call);
            }
        }
    }
    json!({"role":"assistant","content":null,"tool_calls":calls})
}

fn roundtrip(tokenizer: &Tokenizer, count: usize) {
    let mut body = json!({
        "model":MODEL, "reasoning_effort":"off",
        "messages":[{"role":"user","content":"Look up active records."}],
        "tools":[{"type":"function","function":{"name":"lookup","parameters":{
            "type":"object","properties":{"limit":{"type":"integer"},"active":{"type":"boolean"}}
        }}}]
    });
    let mut history = render(tokenizer, &body);
    let mut generated = Vec::new();
    for limit in (3..).take(count) {
        generated.push(TOOL_OPEN);
        generated.extend(tokenizer.encode_text(&format!(
            "\n<function=lookup>\n<parameter=limit>\n{limit}\n</parameter>\n<parameter=active>\ntrue\n</parameter>\n</function>\n"
        )));
        generated.push(TOOL_CLOSE);
    }
    generated.push(IM_END);
    let meta = CompletionMeta {
        request_id: "order",
        model: MODEL,
        created: 0,
    };
    let parser = || {
        ResponseParser::new(
            tokenizer,
            meta.request_id,
            ResponseStart::Content,
            history.len(),
        )
        .with_tools(body["tools"].as_array().unwrap())
    };
    let bulk = parser().push(&generated).unwrap();
    let parsed = ParsedResponse::from_deltas(bulk.clone()).unwrap();
    let plain = meta.response(&parsed)["choices"][0]["message"].clone();
    let mut stream = parser();
    let mut deltas = Vec::new();
    let mut closed = 0;
    for &id in &generated {
        let batch = stream.push(&[id]).unwrap();
        // An interrupted stream must never expose an unfinished call.
        let emitted = batch
            .iter()
            .filter(|d| matches!(d, Delta::ToolCall(_)))
            .count();
        assert_eq!(emitted, usize::from(id == TOOL_CLOSE));
        closed += emitted;
        deltas.extend(batch);
    }
    assert_eq!(closed, count);
    assert_eq!(deltas, bulk);
    let mut interrupted = parser();
    let partial = interrupted.push(&generated[..generated.len() - 2]).unwrap();
    assert_eq!(
        partial
            .iter()
            .filter(|d| matches!(d, Delta::ToolCall(_)))
            .count(),
        count - 1
    );
    assert!(interrupted.finish_length().is_err());

    let sse = streamed_message(&meta, &deltas);
    assert_eq!(sse, plain);
    let messages = body["messages"].as_array_mut().unwrap();
    messages.push(plain);
    for (index, call) in parsed.tool_calls.iter().enumerate() {
        assert_eq!(call.arguments, json!({"limit":3 + index,"active":true}));
        assert_eq!(
            sse["tool_calls"][index]["function"]["arguments"],
            format!(r#"{{"limit":{},"active":true}}"#, 3 + index)
        );
        messages.push(
            json!({"role":"tool","tool_call_id":call.id,"content":format!("result {index}")}),
        );
    }
    assert_eq!(parsed.tool_calls.len(), count);
    history.extend(generated);
    let baseline = render(tokenizer, &body);
    assert!(baseline.starts_with(&history));

    // Perturb only the final call, leaving the first call intact for count=2.
    let limit = 2 + count;
    for (case, args, same_ids) in [
        (
            "original",
            format!(r#"{{"limit":{limit},"active":true}}"#),
            true,
        ),
        (
            "whitespace",
            format!(r#"{{ "limit" : {limit}, "active": true }}"#),
            true,
        ),
        (
            "reversed",
            format!(r#"{{"active":true,"limit":{limit}}}"#),
            false,
        ),
        (
            "float",
            format!(r#"{{"limit":{limit}.0,"active":true}}"#),
            false,
        ),
        (
            "reversed_float",
            format!(r#"{{"active":true,"limit":{limit}.0}}"#),
            false,
        ),
        ("edited", r#"{"limit":7,"active":true}"#.into(), false),
        (
            "number_as_text",
            format!(r#"{{"limit":"{limit}","active":true}}"#),
            true,
        ),
        (
            "duplicate",
            format!(r#"{{"limit":7,"limit":{limit},"active":true}}"#),
            true,
        ),
    ] {
        let mut next = body.clone();
        next["messages"][1]["tool_calls"][count - 1]["function"]["arguments"] = json!(args);
        let ids = render(tokenizer, &next);
        let common = history.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        // Equal rendering alone cannot establish semantic equivalence of ambiguous inputs.
        assert_eq!(ids == baseline, same_ids, "{case}");
        assert_eq!(common == history.len(), same_ids, "{case}");
        println!(
            "tool_order {}",
            json!({"calls":count,"case":case,"history_tokens":history.len(),
            "common_prefix_tokens":common,"first_difference":(!same_ids).then_some(common),
            "history_id":history.get(common),"next_id":(!same_ids).then(||ids[common])})
        );
    }

    // A JavaScript client can shorten a floating point literal without moving the key.
    let mut numeric = body.clone();
    numeric["tools"][0]["function"]["parameters"]["properties"]["limit"]["type"] = json!("number");
    let integer_ids = render(tokenizer, &numeric);
    numeric["messages"][1]["tool_calls"][count - 1]["function"]["arguments"] =
        json!(format!(r#"{{"limit":{limit}.0,"active":true}}"#));
    let float_ids = render(tokenizer, &numeric);
    let first = float_ids
        .iter()
        .zip(&integer_ids)
        .position(|(a, b)| a != b)
        .expect("normalizing a decimal must change the rendered prefix");
    println!(
        "tool_order {}",
        json!({"calls":count,"case":"number_normalized","common_prefix_tokens":first,
            "first_difference":first,"history_id":float_ids[first],"next_id":integer_ids[first]})
    );

    let mut unknown = body.clone();
    unknown["messages"][2]["tool_call_id"] = json!("unknown");
    assert!(ChatRequest::parse(&unknown, MODEL).is_err());
    if count == 2 {
        body["messages"][1]["tool_calls"]
            .as_array_mut()
            .unwrap()
            .swap(0, 1);
        assert_ne!(render(tokenizer, &body), baseline);
    }
}

#[test]
fn synthetic_tool_arguments() {
    let tokenizer = byte_tokenizer();
    for count in [1, 2] {
        roundtrip(&tokenizer, count);
    }
}

#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn pinned_tool_arguments() {
    let tokenizer = pinned_tokenizer();
    for count in [1, 2] {
        roundtrip(&tokenizer, count);
    }
}
