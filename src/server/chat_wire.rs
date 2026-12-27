use crate::protocol::{
    ChatOptions, Delta, FinishReason, ParsedResponse, ReasoningEffort, ResponseStart, ToolCall,
    Usage,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{self, Write};

pub struct CompletionMeta<'a> {
    pub request_id: &'a str,
    pub model: &'a str,
    pub created: u64,
}

pub struct ChatRequest<'a> {
    pub messages: &'a [Value],
    pub tools: Option<&'a [Value]>,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: usize,
    pub options: ChatOptions,
    pub response_start: ResponseStart,
}

impl<'a> ChatRequest<'a> {
    pub fn parse(body: &'a Value, model: &str) -> io::Result<Self> {
        let field = |name| body.get(name).filter(|value| !value.is_null());
        if field("model").and_then(Value::as_str) != Some(model) {
            return Err(invalid("model must match the served model"));
        }
        let messages = field("messages")
            .and_then(Value::as_array)
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| invalid("messages must be a nonempty array"))?;
        let tools = field("tools")
            .map(|value| {
                value
                    .as_array()
                    .map(Vec::as_slice)
                    .ok_or_else(|| invalid("tools must be an array"))
            })
            .transpose()?;
        let mut names = HashSet::new();
        for tool in tools.unwrap_or_default() {
            let name = function_name(tool)?;
            if !names.insert(name) {
                return Err(invalid("duplicate tool name"));
            }
            let definition = &tool["function"];
            if definition
                .get("parameters")
                .is_some_and(|value| !value.is_null() && !value.is_object())
            {
                return Err(invalid("function parameters must be a JSON object"));
            }
            if flag(
                definition.get("strict").filter(|value| !value.is_null()),
                "function.strict",
            )? == Some(true)
            {
                return Err(invalid("strict tool schemas require constrained decoding"));
            }
        }
        validate_tool_transcript(messages)?;
        for (name, expected) in [
            ("temperature", 0.0),
            ("top_p", 1.0),
            ("n", 1.0),
            ("presence_penalty", 0.0),
            ("frequency_penalty", 0.0),
        ] {
            if field(name).is_some_and(|value| value.as_f64() != Some(expected)) {
                return Err(invalid(format!(
                    "{name} must be {expected} for greedy generation"
                )));
            }
        }
        for name in [
            "stop",
            "top_logprobs",
            "logit_bias",
            "functions",
            "function_call",
            "audio",
            "prediction",
        ] {
            if field(name).is_some() {
                return Err(invalid(format!("{name} is unsupported")));
            }
        }
        if field("modalities").is_some_and(|value| {
            value
                .as_array()
                .is_none_or(|modes| modes.len() != 1 || modes[0].as_str() != Some("text"))
        }) {
            return Err(invalid("only text output is supported"));
        }
        if flag(field("parallel_tool_calls"), "parallel_tool_calls")? == Some(false) {
            return Err(invalid("parallel_tool_calls=false is unsupported"));
        }
        if flag(field("logprobs"), "logprobs")? == Some(true) {
            return Err(invalid("logprobs is unsupported"));
        }
        if field("response_format")
            .is_some_and(|value| value.get("type").and_then(Value::as_str) != Some("text"))
        {
            return Err(invalid("only text response format is supported"));
        }
        if field("tool_choice").is_some_and(|value| value.as_str() != Some("auto")) {
            return Err(invalid("tool_choice must be auto"));
        }

        let stream = flag(field("stream"), "stream")?.unwrap_or(false);
        let include_usage = match field("stream_options") {
            Some(value) if stream && value.is_object() => {
                flag(value.get("include_usage"), "stream_options.include_usage")?.unwrap_or(false)
            }
            Some(_) => return Err(invalid("stream_options requires stream=true and an object")),
            None => false,
        };
        let token_limit = |name| {
            field(name)
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(|count| usize::try_from(count).ok())
                        .filter(|&count| count > 0)
                        .ok_or_else(|| invalid(format!("{name} must be a positive integer")))
                })
                .transpose()
        };
        let completion_limit = token_limit("max_completion_tokens")?;
        let legacy_limit = token_limit("max_tokens")?;
        if matches!((completion_limit, legacy_limit), (Some(a), Some(b)) if a != b) {
            return Err(invalid("max_completion_tokens and max_tokens must agree"));
        }

        let template = field("chat_template_kwargs")
            .map(|value| {
                value
                    .as_object()
                    .ok_or_else(|| invalid("chat_template_kwargs must be an object"))
            })
            .transpose()?;
        if template.is_some_and(|settings| {
            settings.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "enable_thinking" | "reasoning_effort" | "preserve_thinking"
                )
            })
        }) {
            return Err(invalid("unsupported chat template setting"));
        }
        let setting = |name| {
            let direct = field(name);
            let nested = template
                .and_then(|settings| settings.get(name))
                .filter(|value| !value.is_null());
            if direct.zip(nested).is_some_and(|(a, b)| a != b) {
                return Err(invalid(format!("conflicting values for {name}")));
            }
            Ok(direct.or(nested))
        };
        let reasoning_effort = match setting("reasoning_effort")? {
            None => None,
            Some(value) => Some(match value.as_str() {
                Some("off") => ReasoningEffort::Off,
                Some("low") => ReasoningEffort::Low,
                Some("high") => ReasoningEffort::High,
                Some("xhigh") => ReasoningEffort::XHigh,
                _ => return Err(invalid("reasoning_effort must be off, low, high, or xhigh")),
            }),
        };
        let options = ChatOptions {
            add_generation_prompt: true,
            enable_thinking: flag(setting("enable_thinking")?, "enable_thinking")?,
            reasoning_effort,
            preserve_thinking: flag(setting("preserve_thinking")?, "preserve_thinking")?
                .unwrap_or(true),
        };
        let response_start = match options.effort()? {
            ReasoningEffort::Off => ResponseStart::Content,
            _ => ResponseStart::Reasoning,
        };
        Ok(Self {
            messages,
            tools,
            stream,
            include_usage,
            max_tokens: completion_limit.or(legacy_limit).unwrap_or(256),
            options,
            response_start,
        })
    }
}

fn function_name(tool: &Value) -> io::Result<&str> {
    if tool["type"] != "function" {
        return Err(invalid("tool type must be function"));
    }
    tool["function"]["name"]
        .as_str()
        .filter(|name| {
            (1..=64).contains(&name.len())
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        })
        .ok_or_else(|| {
            invalid(
                "tool function name must use 1 to 64 ASCII letters, digits, underscores or hyphens",
            )
        })
}

fn validate_tool_transcript(messages: &[Value]) -> io::Result<()> {
    let mut seen = HashSet::new();
    let mut pending = HashSet::new();
    for message in messages {
        if message["role"] == "tool" {
            if message["content"].is_null() {
                return Err(invalid("tool result requires text content"));
            }
            let id = message["tool_call_id"]
                .as_str()
                .ok_or_else(|| invalid("tool result requires a tool_call_id"))?;
            if !pending.remove(id) {
                return Err(invalid("tool result must match one pending assistant call"));
            }
            continue;
        }
        if !pending.is_empty() {
            return Err(invalid(
                "assistant calls require tool results before the next message",
            ));
        }
        if message["role"] == "assistant" && !message["tool_calls"].is_null() {
            let calls = message["tool_calls"]
                .as_array()
                .ok_or_else(|| invalid("assistant tool_calls must be an array"))?;
            for call in calls {
                function_name(call)?;
                let id = call["id"]
                    .as_str()
                    .filter(|id| !id.trim().is_empty())
                    .ok_or_else(|| invalid("assistant tool call requires an ID"))?;
                if !seen.insert(id) {
                    return Err(invalid("duplicate assistant tool call ID"));
                }
                let args = call["function"]["arguments"].as_str().ok_or_else(|| {
                    invalid("tool arguments must be a JSON object encoded as a string")
                })?;
                let _: serde_json::Map<String, Value> =
                    serde_json::from_str(args).map_err(|_| {
                        invalid("tool arguments must be a JSON object encoded as a string")
                    })?;
                pending.insert(id);
            }
        }
    }
    if !pending.is_empty() {
        return Err(invalid("assistant calls are missing tool results"));
    }
    Ok(())
}

fn flag(value: Option<&Value>, name: &str) -> io::Result<Option<bool>> {
    value
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| invalid(format!("{name} must be a boolean")))
        })
        .transpose()
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

impl CompletionMeta<'_> {
    pub fn response(&self, response: &ParsedResponse) -> Value {
        self.response_with_cached_tokens(response, 0)
    }

    pub(crate) fn response_with_cached_tokens(
        &self,
        response: &ParsedResponse,
        cached_tokens: usize,
    ) -> Value {
        let mut message = json!({"role": response.role, "content": response.content});
        if let Some(reasoning) = &response.reasoning_content {
            message["reasoning_content"] = json!(reasoning);
        }
        if !response.tool_calls.is_empty() {
            message["tool_calls"] = Value::Array(response.tool_calls.iter().map(tool).collect());
        }
        json!({
            "id": self.request_id,
            "created": self.created,
            "object": "chat.completion",
            "model": self.model,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish_reason(response.finish_reason)}],
            "usage": usage(response.usage, cached_tokens),
        })
    }

    /// Writes a delta from the committed-token parser. Its `Finished` delta terminates the stream.
    pub fn write_delta(
        &self,
        output: &mut impl Write,
        delta: &Delta,
        include_usage: bool,
    ) -> io::Result<()> {
        self.write_delta_with_cached_tokens(output, delta, include_usage, 0)
    }

    pub(crate) fn write_delta_with_cached_tokens(
        &self,
        output: &mut impl Write,
        delta: &Delta,
        include_usage: bool,
        cached_tokens: usize,
    ) -> io::Result<()> {
        let (payload, finish) = match delta {
            Delta::Assistant => (json!({"role": "assistant"}), None),
            Delta::Reasoning(reasoning) => (json!({"reasoning_content": reasoning}), None),
            Delta::Content(content) => (json!({"content": content}), None),
            Delta::ToolCall(call) => {
                let mut part = tool(call);
                part["index"] = json!(call.index);
                (json!({"tool_calls": [part]}), None)
            }
            Delta::Finished(reason, _) => (json!({}), Some(finish_reason(*reason))),
        };
        let mut chunk =
            self.chunk(json!([{"index": 0, "delta": payload, "finish_reason": finish}]));
        if include_usage {
            chunk["usage"] = Value::Null;
        }
        line(output, &chunk)?;
        if let Delta::Finished(_, counts) = delta {
            if include_usage {
                let mut totals = self.chunk(json!([]));
                totals["usage"] = usage(*counts, cached_tokens);
                line(output, &totals)?;
            }
            output.write_all(b"data: [DONE]\n\n")?;
        }
        output.flush()
    }

    fn chunk(&self, choices: Value) -> Value {
        json!({
            "id": self.request_id,
            "created": self.created,
            "object": "chat.completion.chunk",
            "model": self.model,
            "choices": choices,
        })
    }
}

fn finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Length => "length",
    }
}

fn usage(value: Usage, cached_tokens: usize) -> Value {
    json!({"prompt_tokens": value.prompt_tokens, "completion_tokens": value.completion_tokens,
           "total_tokens": value.total_tokens, "prompt_tokens_details": {"cached_tokens": cached_tokens}})
}

fn tool(call: &ToolCall) -> Value {
    json!({
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments.to_string()},
    })
}

fn line(output: &mut impl Write, chunk: &Value) -> io::Result<()> {
    output.write_all(b"data: ")?;
    serde_json::to_writer(&mut *output, chunk)?;
    output.write_all(b"\n\n")
}

#[cfg(test)]
#[path = "chat_wire/tests.rs"]
mod tests;
