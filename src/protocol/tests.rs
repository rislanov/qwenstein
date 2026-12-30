use super::*;
use serde_json::Value;
use std::env;
use std::path::PathBuf;

fn fixtures() -> Value {
    serde_json::from_str(include_str!(
        "../../tests/fixtures/qwen4-protocol/fixtures.json"
    ))
    .unwrap()
}

pub(super) fn pinned_tokenizer() -> Tokenizer {
    let dir = PathBuf::from(env::var_os("QWENSTEIN_MODEL_DIR").expect("set QWENSTEIN_MODEL_DIR"));
    let stem = "Qwen4-35B-A3B-UD-Q4_K_M-0000";
    let mut model = Model::open(
        dir.join(format!("{stem}1-of-00002.gguf")),
        dir.join(format!("{stem}2-of-00002.gguf")),
    )
    .unwrap();
    Tokenizer::from_model(&mut model).unwrap()
}

fn ids(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|id| u32::try_from(id.as_u64().unwrap()).unwrap())
        .collect()
}

#[cfg(feature = "runtime")]
#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn counts_generated_text_ids_independently_of_parser_deltas() {
    let tokenizer = pinned_tokenizer();
    let counts = std::cell::Cell::default();
    let reasoning = tokenizer.encode_text("inspect the file");
    let content = tokenizer.encode_text("Done.");
    let mut generated = vec![THINK_OPEN];
    generated.extend(&reasoning);
    generated.push(THINK_CLOSE);
    generated.extend(&content);
    generated.push(IM_END);
    let mut parser =
        ResponseParser::new(&tokenizer, "test", ResponseStart::Body, 7).with_token_counts(&counts);
    let response = ParsedResponse::from_deltas(parser.push(&generated).unwrap()).unwrap();
    let counts = counts.get();
    assert_eq!(counts.generated, generated.len());
    assert_eq!(counts.generated, response.usage.completion_tokens);
    assert_eq!(counts.reasoning, reasoning.len());
    assert_eq!(counts.content, content.len());
}

#[cfg(feature = "chat-http")]
#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn g4_numeric_tag_replays_as_text() {
    use crate::chat_wire::ChatRequest;
    use serde_json::json;

    let tokenizer = pinned_tokenizer();
    let tools = [json!({
        "type": "function",
        "function": {"name": "registry_tags", "parameters": {
            "type": "object", "properties": {"middle": {"type": "string"}}, "required": ["middle"]
        }}
    })];
    let markup =
        "\n<function=registry_tags>\n<parameter=middle>\n85e0641271\n</parameter>\n</function>\n";
    let mut generated = vec![TOOL_OPEN];
    generated.extend(tokenizer.encode_text(markup));
    generated.extend([TOOL_CLOSE, IM_END]);
    let mut parser =
        ResponseParser::new(&tokenizer, "g4", ResponseStart::Content, 0).with_tools(&tools);
    let parsed = ParsedResponse::from_deltas(parser.push(&generated).unwrap()).unwrap();
    let [call] = parsed.tool_calls.as_slice() else {
        panic!("expected one tool call");
    };
    assert_eq!(call.arguments, json!({"middle": "85e0641271"}));
    let body = json!({
        "model": "qwen4-local", "tools": tools, "enable_thinking": false,
        "messages": [
            {"role": "user", "content": "Retrieve the middle tag."},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": call.id, "type": "function",
                "function": {"name": call.name, "arguments": call.arguments.to_string()}
            }]},
            {"role": "tool", "tool_call_id": call.id, "content": "Receipt TX-17"}
        ]
    });
    let request = ChatRequest::parse(&body, "qwen4-local").unwrap();
    let prompt = tokenizer
        .encode_chat(request.messages, request.tools, request.options)
        .unwrap();
    assert!(!prompt.is_empty() && prompt.len() < 4096);
    println!(
        "bare={} replay_prompt_tokens={}",
        call.arguments,
        prompt.len()
    );
}

#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn official_prompt_ids_and_revised_tool_result_prefix() {
    let fixtures = fixtures();
    let tokenizer = pinned_tokenizer();
    let mut results = std::collections::HashMap::new();
    for (name, fixture) in fixtures["prompts"].as_object().unwrap() {
        let settings = &fixture["settings"];
        let reasoning_effort = match settings["reasoning_effort"].as_str() {
            Some("xhigh") => Some(ReasoningEffort::XHigh),
            Some("high") => Some(ReasoningEffort::High),
            Some("low") => Some(ReasoningEffort::Low),
            Some("off") => Some(ReasoningEffort::Off),
            None => None,
            invalid => panic!("unexpected fixture setting {invalid:?}"),
        };
        let actual = tokenizer
            .encode_chat(
                fixture["messages"].as_array().unwrap(),
                fixture["tools"].as_array().map(Vec::as_slice),
                ChatOptions {
                    add_generation_prompt: settings["add_generation_prompt"].as_bool().unwrap(),
                    enable_thinking: settings["enable_thinking"].as_bool(),
                    reasoning_effort,
                    preserve_thinking: settings["preserve_thinking"].as_bool().unwrap_or(true),
                },
            )
            .unwrap();
        assert_eq!(actual, ids(&fixture["ids"]), "{name}");
        results.insert(name.as_str(), actual);
    }
    let common = results["two_tools_drop_old"]
        .iter()
        .zip(&results["two_tools_revised_result"])
        .take_while(|(a, b)| a == b)
        .count();
    assert_eq!(
        common as u64,
        fixtures["revised_result_common_prefix_tokens"]
    );
    let error = tokenizer
        .encode_chat(
            &[],
            None,
            ChatOptions {
                enable_thinking: Some(false),
                reasoning_effort: Some(ReasoningEffort::Low),
                ..ChatOptions::default()
            },
        )
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
}

#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn stream_reconstructs_the_official_assistant_and_tool_calls() {
    let fixtures = fixtures();
    let fixture = &fixtures["streaming"];
    let expected = &fixture["official_parsed"];
    let tokenizer = pinned_tokenizer();
    let generated = ids(&fixture["generated_ids"]);
    let prompt_tokens = fixture["usage_all_generated_ids_including_eos"]["prompt_tokens"]
        .as_u64()
        .unwrap() as usize;
    let request_id = "fixture";
    let parsed = tokenizer
        .parse_response(
            &generated,
            request_id,
            ResponseStart::Reasoning,
            prompt_tokens,
        )
        .unwrap();
    assert_eq!(parsed.role, "assistant");
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        expected["reasoning_content"].as_str()
    );
    assert_eq!(parsed.content.as_deref(), expected["content"].as_str());
    assert_eq!(parsed.finish_reason, FinishReason::ToolCalls);
    assert_eq!(
        parsed.usage,
        Usage {
            prompt_tokens,
            completion_tokens: generated.len(),
            total_tokens: prompt_tokens + generated.len()
        }
    );
    for (index, (actual, expected)) in parsed
        .tool_calls
        .iter()
        .zip(expected["tool_calls"].as_array().unwrap())
        .enumerate()
    {
        assert_eq!(actual.index, index);
        assert_eq!(actual.id, format!("call_fixture_{index}"));
        assert_eq!(actual.name, expected["name"]);
        assert_eq!(actual.arguments, expected["arguments"]);
    }
    assert_eq!(
        parsed.tool_calls.len(),
        expected["tool_calls"].as_array().unwrap().len()
    );

    let mut stream = ResponseParser::new(
        &tokenizer,
        request_id,
        ResponseStart::Reasoning,
        prompt_tokens,
    );
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut role_count = 0;
    let mut calls = Vec::new();
    let mut finish = Vec::new();
    for token in generated {
        for delta in stream.push(&[token]).unwrap() {
            match delta {
                Delta::Assistant => role_count += 1,
                Delta::Reasoning(text) => reasoning.push_str(&text),
                Delta::Content(text) => content.push_str(&text),
                Delta::ToolCall(call) => calls.push(call),
                Delta::Finished(reason, usage) => finish.push((reason, usage)),
            }
        }
    }
    assert_eq!(role_count, 1);
    assert_eq!(Some(reasoning), parsed.reasoning_content);
    assert_eq!(Some(content), parsed.content);
    assert_eq!(calls, parsed.tool_calls);
    assert_eq!(finish, [(parsed.finish_reason, parsed.usage)]);
    assert!(stream.push(&[IM_END]).unwrap().is_empty());

    let body = ids(&fixture["parse_body_ids"]);
    let body_parsed = tokenizer
        .parse_response(&body, request_id, ResponseStart::Body, 0)
        .unwrap();
    assert_eq!(body_parsed.content, parsed.content);
    assert_eq!(body_parsed.reasoning_content, parsed.reasoning_content);
    assert_eq!(body_parsed.tool_calls, parsed.tool_calls);
    assert!(
        tokenizer
            .parse_response(&body[..body.len() - 2], request_id, ResponseStart::Body, 0)
            .is_err()
    );
}

fn byte_tokenizer() -> Tokenizer {
    let bpe = CoreBPE::new(
        (0..=u8::MAX)
            .map(|byte| (vec![byte], u32::from(byte)))
            .collect(),
        CONTROLS
            .into_iter()
            .map(|(id, tag)| (tag.into(), id))
            .collect(),
        PATTERN,
    )
    .unwrap();
    let template = concat!(
        r"{{- '# Tools\n' -}}",
        r"{{- '</tools>\n' -}}",
        r"{{- '<tool_call>\n<function={function-name}>\n</function>\n</tool_call>' -}}",
    );
    Tokenizer {
        bpe,
        tools: chat::ToolGuide::from_template(template).unwrap(),
    }
}

#[cfg(feature = "chat-http")]
fn check_bare_boolean_wire(tokenizer: &Tokenizer) {
    use super::response::BareBooleanMode::{Compatible, Shadow, Strict};
    use crate::chat_wire::CompletionMeta;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let meta = CompletionMeta {
        request_id: "bool",
        model: "qwen4-local",
        created: 0,
    };
    let tools = [
        json!({"type":"function","function":{"name":"register","parameters":{"type":"object","properties":{"value":{"type":"boolean"}}}}}),
        json!({"type":"function","function":{"name":"describe","parameters":{"type":"object","properties":{"value":{"type":"string"}}}}}),
    ];
    let block = |name, text, newline| {
        [
            "",
            &format!("<function={name}>"),
            "<parameter=value>",
            text,
            "</parameter>",
            "</function>",
            "",
        ]
        .join(newline)
    };
    let make_ids = |markup: &str| {
        [
            vec![TOOL_OPEN],
            tokenizer.encode_text(markup),
            vec![TOOL_CLOSE],
        ]
        .concat()
    };
    let full = [
        make_ids(&block("register", "False", "\r\n")),
        make_ids(&block("describe", "False", "\n")),
        make_ids(&block("register", "True", "\n")),
        vec![IM_END],
    ]
    .concat();
    let parse = |mode| {
        let matches = AtomicUsize::new(0);
        let parser = || {
            ResponseParser::new(tokenizer, "bool", ResponseStart::Content, 12)
                .with_tools(&tools)
                .with_bare_boolean(mode, &matches)
        };
        let bulk = parser().push(&full).unwrap();
        matches.store(0, Ordering::Relaxed);
        let mut stream = parser();
        let mut deltas = Vec::new();
        for &id in &full {
            let batch = stream.push(&[id]).unwrap();
            if id != TOOL_CLOSE {
                assert!(
                    batch
                        .iter()
                        .all(|delta| !matches!(delta, Delta::ToolCall(_)))
                );
            }
            deltas.extend(batch);
        }
        assert_eq!(bulk, deltas);
        let response = ParsedResponse::from_deltas(bulk).unwrap();
        let plain = meta.response_with_cached_tokens(&response, 7);
        let mut sse = Vec::new();
        for delta in &deltas {
            meta.write_delta_with_cached_tokens(&mut sse, delta, true, 7)
                .unwrap();
        }
        let sse = String::from_utf8(sse).unwrap();
        assert_eq!(sse.matches("data: [DONE]\n\n").count(), 1);
        let chunks: Vec<Value> = sse
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|line| *line != "[DONE]")
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(chunks.last().unwrap()["choices"], json!([]));
        assert_eq!(chunks.last().unwrap()["usage"], plain["usage"]);
        assert_eq!(plain["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
        assert_eq!(
            chunks[chunks.len() - 2]["choices"][0]["finish_reason"],
            plain["choices"][0]["finish_reason"]
        );
        let mut calls = Vec::new();
        for parts in chunks
            .iter()
            .filter_map(|row| row["choices"][0]["delta"]["tool_calls"].as_array())
        {
            for part in parts {
                let mut call = part.as_object().unwrap().clone();
                assert_eq!(call.remove("index"), Some(json!(calls.len())));
                calls.push(Value::Object(call));
            }
        }
        assert_eq!(plain["choices"][0]["message"]["tool_calls"], json!(calls));
        (
            plain,
            sse,
            response.tool_calls,
            matches.load(Ordering::Relaxed),
        )
    };
    let (strict_plain, strict_sse, strict, strict_matches) = parse(Strict);
    assert_eq!(strict[0].arguments["value"], "False");
    assert_eq!(strict[2].arguments["value"], "True");
    assert_eq!(strict_matches, 0);
    let (compatible_plain, _, compatible, compatible_matches) = parse(Compatible);
    assert_eq!(compatible[0].arguments["value"], false);
    assert_eq!(compatible[1], strict[1]);
    assert_eq!(compatible[2].arguments["value"], true);
    assert_eq!(compatible_matches, 2);
    let wire = &compatible_plain["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(wire["id"], "call_bool_0");
    assert_eq!(
        serde_json::from_str::<Value>(wire["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({"value": false})
    );
    let (shadow_plain, shadow_sse, _, shadow_matches) = parse(Shadow);
    assert_eq!(
        serde_json::to_vec(&strict_plain).unwrap(),
        serde_json::to_vec(&shadow_plain).unwrap()
    );
    assert_eq!(strict_sse, shadow_sse);
    assert_eq!(shadow_matches, 2);

    let mut unfinished = make_ids(&block("register", "True", "\n"));
    unfinished.pop();
    let hits = AtomicUsize::new(0);
    let mut parser = ResponseParser::new(tokenizer, "bool", ResponseStart::Content, 12)
        .with_tools(&tools)
        .with_bare_boolean(Compatible, &hits);
    let mut deltas = parser.push(&unfinished).unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    deltas.extend(parser.finish_budget().unwrap());
    let response = ParsedResponse::from_deltas(deltas).unwrap();
    assert!(response.tool_calls.is_empty());
    assert_eq!(response.finish_reason, FinishReason::Length);
    assert_eq!(hits.load(Ordering::Relaxed), 0);
    println!(
        "qwenstein test evidence {}",
        json!({"strict": strict_matches, "compatible": compatible_matches, "shadow": shadow_matches,
               "unfinished": hits.load(Ordering::Relaxed)})
    );
}

#[cfg(feature = "chat-http")]
#[test]
fn bare_boolean_fragmented_sse_and_plain() {
    check_bare_boolean_wire(&byte_tokenizer());
}

#[cfg(feature = "chat-http")]
#[test]
#[ignore = "requires pinned GGUF shards in QWENSTEIN_MODEL_DIR"]
fn bare_boolean_pinned_sse_and_plain() {
    check_bare_boolean_wire(&pinned_tokenizer());
}

#[test]
fn response_stop_and_length_count_only_consumed_ids() {
    let tokenizer = byte_tokenizer();
    let capped = tokenizer
        .parse_response(&[b'X'.into()], "r", ResponseStart::Content, 3)
        .unwrap();
    assert_eq!(capped.finish_reason, FinishReason::Length);
    assert_eq!(capped.content.as_deref(), Some("X"));
    assert_eq!(capped.usage.completion_tokens, 1);
    let eos = tokenizer
        .parse_response(
            &[b'X'.into(), END_OF_TEXT, b'Y'.into()],
            "r",
            ResponseStart::Content,
            3,
        )
        .unwrap();
    assert_eq!(eos.finish_reason, FinishReason::Stop);
    assert_eq!(eos.content.as_deref(), Some("X"));
    assert_eq!(
        eos.usage,
        Usage {
            prompt_tokens: 3,
            completion_tokens: 2,
            total_tokens: 5
        }
    );
}

#[cfg(feature = "chat-http")]
#[test]
fn serving_budget_keeps_partial_reasoning_and_hides_incomplete_tools() {
    let tokenizer = byte_tokenizer();
    let mut thinking = ResponseParser::new(&tokenizer, "r", ResponseStart::Reasoning, 4);
    let mut deltas = thinking.push(&[b'X'.into(), 0xe2]).unwrap();
    deltas.extend(thinking.finish_budget().unwrap());
    let response = ParsedResponse::from_deltas(deltas).unwrap();
    assert_eq!(response.reasoning_content.as_deref(), Some("X\u{fffd}"));
    assert_eq!(response.finish_reason, FinishReason::Length);
    assert_eq!(response.usage.total_tokens, 6);

    let mut tool = ResponseParser::new(&tokenizer, "r", ResponseStart::Content, 4);
    let mut deltas = tool.push(&[TOOL_OPEN, b'X'.into()]).unwrap();
    deltas.extend(tool.finish_budget().unwrap());
    let response = ParsedResponse::from_deltas(deltas).unwrap();
    assert!(response.content.is_none() && response.tool_calls.is_empty());
    assert_eq!(response.finish_reason, FinishReason::Length);
    assert_eq!(response.usage.total_tokens, 6);
}

#[test]
#[ignore = "requires the two pinned GGUF files in QWENSTEIN_MODEL_DIR"]
fn inactive_controls_and_invalid_utf8_follow_official_parser() {
    let tokenizer = pinned_tokenizer();
    let fixtures = fixtures();
    for (name, fixture) in fixtures["response_cases"].as_object().unwrap() {
        let generated = ids(&fixture["ids"]);
        let parsed = tokenizer
            .parse_response(&generated, name, ResponseStart::Body, 0)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = &fixture["official_parsed"];
        let expected_calls = expected["tool_calls"].as_array().unwrap();
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            expected["reasoning_content"].as_str(),
            "{name}"
        );
        assert_eq!(
            parsed.content.as_deref(),
            expected["content"].as_str(),
            "{name}"
        );
        assert_eq!(parsed.tool_calls.len(), expected_calls.len(), "{name}");
        for (actual, expected) in parsed.tool_calls.iter().zip(expected_calls) {
            assert_eq!(actual.name, expected["name"], "{name}");
            assert_eq!(actual.arguments, expected["arguments"], "{name}");
        }

        let mut stream = ResponseParser::new(&tokenizer, name, ResponseStart::Body, 0);
        let mut deltas = Vec::new();
        for token in generated {
            deltas.extend(stream.push(&[token]).unwrap());
        }
        deltas.extend(stream.finish_length().unwrap());
        let mut reasoning = None::<String>;
        let mut content = None::<String>;
        let mut calls = Vec::new();
        for delta in deltas {
            match delta {
                Delta::Reasoning(text) => reasoning.get_or_insert_default().push_str(&text),
                Delta::Content(text) => content.get_or_insert_default().push_str(&text),
                Delta::ToolCall(call) => calls.push(call),
                Delta::Assistant | Delta::Finished(_, _) => {}
            }
        }
        assert_eq!(reasoning, parsed.reasoning_content, "{name}");
        assert_eq!(content, parsed.content, "{name}");
        assert_eq!(calls, parsed.tool_calls, "{name}");
    }
}

#[test]
fn malformed_tools_fail_without_a_tool_delta() {
    let tokenizer = byte_tokenizer();
    let mut stream = ResponseParser::new(&tokenizer, "r", ResponseStart::Content, 0);
    assert_eq!(stream.push(&[TOOL_OPEN]).unwrap(), [Delta::Assistant]);
    assert!(
        stream
            .push(&tokenizer.encode_text("\n<function=bad>\nbad\n</function>\n"))
            .unwrap()
            .is_empty()
    );
    assert!(
        stream
            .push(&[TOOL_CLOSE])
            .unwrap_err()
            .to_string()
            .contains("markup")
    );
    assert!(stream.push(&[IM_END]).is_err());
    assert!(stream.finish_length().is_err());
}

mod tool_order;
