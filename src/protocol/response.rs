use super::{
    END_OF_TEXT, IM_END, THINK_CLOSE, THINK_OPEN, TOOL_CLOSE, TOOL_OPEN, Tokenizer, invalid_data,
    invalid_input,
};
use serde_json::{Map, Number, Value};
#[cfg(feature = "runtime")]
use sha2::{Digest, Sha256};
use std::{
    io,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum BareBooleanMode {
    #[default]
    Strict,
    #[cfg(any(feature = "runtime", test))]
    Shadow,
    Compatible,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResponseStart {
    /// Input starts with the complete assistant body, including a possible think block.
    Body,
    /// The generation prompt already contains the opening think control.
    Reasoning,
    /// The generation prompt already contains a complete empty think block.
    Content,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Delta {
    Assistant,
    Reasoning(String),
    Content(String),
    ToolCall(ToolCall),
    Finished(FinishReason, Usage),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParsedResponse {
    pub role: &'static str,
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub usage: Usage,
}

pub struct ResponseParser<'a> {
    tokenizer: &'a Tokenizer,
    request_id: &'a str,
    tools: &'a [Value],
    phase: Phase,
    role_sent: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    tool_count: usize,
    pending: Vec<u8>,
    bare_boolean: Option<(BareBooleanMode, &'a AtomicUsize)>,
    #[cfg(feature = "runtime")]
    token_counts: Option<&'a std::cell::Cell<ResponseTokenCounts>>,
    #[cfg(feature = "runtime")]
    token_digest: Option<&'a std::cell::RefCell<Sha256>>,
}

#[cfg(feature = "runtime")]
#[derive(Clone, Copy, Default)]
pub(crate) struct ResponseTokenCounts {
    pub generated: usize,
    pub reasoning: usize,
    pub content: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Phase {
    Start,
    Reasoning,
    Content,
    Tool,
    AfterTool,
    Done,
    Failed,
}

impl<'a> ResponseParser<'a> {
    pub fn new(
        tokenizer: &'a Tokenizer,
        request_id: &'a str,
        start: ResponseStart,
        prompt_tokens: usize,
    ) -> Self {
        Self {
            tokenizer,
            request_id,
            tools: &[],
            phase: match start {
                ResponseStart::Body => Phase::Start,
                ResponseStart::Reasoning => Phase::Reasoning,
                ResponseStart::Content => Phase::Content,
            },
            role_sent: false,
            prompt_tokens,
            completion_tokens: 0,
            tool_count: 0,
            pending: Vec::new(),
            bare_boolean: None,
            #[cfg(feature = "runtime")]
            token_counts: None,
            #[cfg(feature = "runtime")]
            token_digest: None,
        }
    }

    /// Associate the response with the tool definitions in its request.
    pub fn with_tools(mut self, tools: &'a [Value]) -> Self {
        self.tools = tools;
        self
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn with_token_counts(
        mut self,
        counts: &'a std::cell::Cell<ResponseTokenCounts>,
    ) -> Self {
        self.token_counts = Some(counts);
        self
    }

    #[cfg(feature = "runtime")]
    pub(crate) fn with_token_digest(mut self, hash: &'a std::cell::RefCell<Sha256>) -> Self {
        self.token_digest = Some(hash);
        self
    }

    #[cfg(any(feature = "runtime", test))]
    pub(crate) fn with_bare_boolean(
        mut self,
        mode: BareBooleanMode,
        matches: &'a AtomicUsize,
    ) -> Self {
        self.bare_boolean = (mode != BareBooleanMode::Strict).then_some((mode, matches));
        self
    }

    /// Push committed target IDs. Tool calls are emitted only after validation.
    pub fn push(&mut self, ids: &[u32]) -> io::Result<Vec<Delta>> {
        if self.phase == Phase::Failed {
            return Err(invalid_input("Qwen4 response parser failed earlier"));
        }
        let mut deltas = Vec::new();
        for &id in ids {
            if self.phase == Phase::Done {
                break;
            }
            self.send_role(&mut deltas);
            self.completion_tokens += 1;
            #[cfg(feature = "runtime")]
            if let Some(hash) = self.token_digest {
                hash.borrow_mut().update(id.to_le_bytes());
            }
            #[cfg(feature = "runtime")]
            if let Some(counts) = self.token_counts {
                let mut observed = counts.get();
                observed.generated += 1;
                match (self.phase, id) {
                    (_, IM_END | END_OF_TEXT)
                    | (Phase::Start, THINK_OPEN)
                    | (Phase::Reasoning, THINK_CLOSE)
                    | (Phase::Start | Phase::Content, TOOL_OPEN) => {}
                    (Phase::Reasoning, _) => observed.reasoning += 1,
                    (Phase::Start | Phase::Content, _) => observed.content += 1,
                    _ => {}
                }
                counts.set(observed);
            }
            let result = self.consume(id, &mut deltas);
            if let Err(error) = result {
                self.phase = Phase::Failed;
                return Err(error);
            }
        }
        Ok(deltas)
    }

    /// Signal that the generation budget expired without an EOS token.
    pub fn finish_length(&mut self) -> io::Result<Vec<Delta>> {
        if self.phase == Phase::Done {
            return Ok(Vec::new());
        }
        let mut deltas = Vec::new();
        self.send_role(&mut deltas);
        if let Err(error) = self.finish(FinishReason::Length, &mut deltas) {
            self.phase = Phase::Failed;
            return Err(error);
        }
        Ok(deltas)
    }

    /// A serving budget may expire inside reasoning or an unfinished tool call.
    /// Keep visible reasoning and discard any tool markup that never completed.
    #[cfg(feature = "chat-http")]
    pub(crate) fn finish_budget(&mut self) -> io::Result<Vec<Delta>> {
        let mut deltas = Vec::new();
        match self.phase {
            Phase::Reasoning => {
                self.emit_text(true, &mut deltas);
                self.phase = Phase::Content;
            }
            Phase::Tool => {
                self.pending.clear();
                self.phase = Phase::AfterTool;
            }
            _ => {}
        }
        deltas.extend(self.finish_length()?);
        Ok(deltas)
    }

    fn send_role(&mut self, deltas: &mut Vec<Delta>) {
        if !self.role_sent {
            self.role_sent = true;
            deltas.push(Delta::Assistant);
        }
    }

    fn consume(&mut self, id: u32, deltas: &mut Vec<Delta>) -> io::Result<()> {
        if matches!(id, IM_END | END_OF_TEXT) {
            let reason = if self.tool_count == 0 {
                FinishReason::Stop
            } else {
                FinishReason::ToolCalls
            };
            return self.finish(reason, deltas);
        }
        if self.phase == Phase::Start {
            if id == THINK_OPEN {
                self.phase = Phase::Reasoning;
                return Ok(());
            }
            self.phase = Phase::Content;
        }
        match (self.phase, id) {
            (Phase::Reasoning, THINK_CLOSE) => {
                self.emit_text(true, deltas);
                // Preserve the distinction between an empty and absent think block.
                deltas.push(Delta::Reasoning(String::new()));
                self.phase = Phase::Content;
            }
            (Phase::Content | Phase::AfterTool, TOOL_OPEN) => {
                self.emit_text(true, deltas);
                self.phase = Phase::Tool;
            }
            (Phase::Tool, TOOL_CLOSE) => {
                let markup = String::from_utf8_lossy(&self.pending);
                let (name, arguments) = parse_tool(&markup, self.tools, self.bare_boolean)?;
                self.pending.clear();
                deltas.push(Delta::ToolCall(ToolCall {
                    index: self.tool_count,
                    id: format!("call_{}_{}", self.request_id, self.tool_count),
                    name,
                    arguments,
                }));
                self.tool_count += 1;
                self.phase = Phase::AfterTool;
            }
            (Phase::Content | Phase::Reasoning, token) => {
                self.pending.extend(self.tokenizer.decode_bytes(&[token])?);
                self.emit_text(false, deltas);
            }
            (Phase::Tool, token) => {
                self.pending.extend(self.tokenizer.decode_bytes(&[token])?);
            }
            (Phase::AfterTool, _) => {}
            _ => unreachable!("only active phases consume Qwen4 response tokens"),
        }
        Ok(())
    }

    fn emit_text(&mut self, boundary: bool, deltas: &mut Vec<Delta>) {
        let mut text = String::new();
        let mut consumed = 0;
        for chunk in self.pending.utf8_chunks() {
            text.push_str(chunk.valid());
            consumed += chunk.valid().len();
            let invalid = chunk.invalid();
            if invalid.is_empty() {
                break;
            }
            // A trailing partial sequence may continue in the next token.
            if !boundary
                && consumed + invalid.len() == self.pending.len()
                && std::str::from_utf8(invalid).is_err_and(|error| error.error_len().is_none())
            {
                break;
            }
            text.push('\u{fffd}');
            consumed += invalid.len();
        }
        self.pending.drain(..consumed);
        if !text.is_empty() {
            deltas.push(if self.phase == Phase::Reasoning {
                Delta::Reasoning(text)
            } else {
                Delta::Content(text)
            });
        }
    }

    fn finish(&mut self, reason: FinishReason, deltas: &mut Vec<Delta>) -> io::Result<()> {
        match self.phase {
            Phase::Reasoning => return Err(invalid_data("Qwen4 reasoning block is incomplete")),
            Phase::Tool => return Err(invalid_data("Qwen4 tool call is incomplete")),
            Phase::Failed => return Err(invalid_input("Qwen4 response parser failed earlier")),
            _ => {}
        }
        self.emit_text(true, deltas);
        self.phase = Phase::Done;
        let total_tokens = self
            .prompt_tokens
            .checked_add(self.completion_tokens)
            .ok_or_else(|| invalid_input("Qwen4 token usage overflow"))?;
        deltas.push(Delta::Finished(
            reason,
            Usage {
                prompt_tokens: self.prompt_tokens,
                completion_tokens: self.completion_tokens,
                total_tokens,
            },
        ));
        Ok(())
    }
}

impl Tokenizer {
    pub fn parse_response(
        &self,
        ids: &[u32],
        request_id: &str,
        start: ResponseStart,
        prompt_tokens: usize,
    ) -> io::Result<ParsedResponse> {
        let mut parser = ResponseParser::new(self, request_id, start, prompt_tokens);
        let mut deltas = parser.push(ids)?;
        deltas.extend(parser.finish_length()?);
        ParsedResponse::from_deltas(deltas)
    }
}

impl ParsedResponse {
    pub(crate) fn from_deltas(deltas: impl IntoIterator<Item = Delta>) -> io::Result<Self> {
        let mut reasoning_content = None::<String>;
        let mut content = None::<String>;
        let mut tool_calls = Vec::new();
        let mut finish = None;
        for event in deltas {
            match event {
                Delta::Assistant => {}
                Delta::Reasoning(text) => reasoning_content.get_or_insert_default().push_str(&text),
                Delta::Content(text) => content.get_or_insert_default().push_str(&text),
                Delta::ToolCall(call) => tool_calls.push(call),
                Delta::Finished(reason, usage) => finish = Some((reason, usage)),
            }
        }
        let (finish_reason, usage) =
            finish.ok_or_else(|| invalid_data("response lacks a finish"))?;
        Ok(Self {
            role: "assistant",
            reasoning_content,
            content,
            tool_calls,
            finish_reason,
            usage,
        })
    }
}

fn parse_tool(
    markup: &str,
    tools: &[Value],
    bare_boolean: Option<(BareBooleanMode, &AtomicUsize)>,
) -> io::Result<(String, Value)> {
    let malformed = || invalid_data("invalid Qwen4 tool-call markup");
    let function = newline(markup)
        .and_then(|text| text.strip_prefix("<function="))
        .ok_or_else(malformed)?;
    let (name, body) = header(function).ok_or_else(malformed)?;
    let mut functions = tools
        .iter()
        .map(|tool| tool.get("function").unwrap_or(tool))
        .filter(|function| function.get("name").and_then(Value::as_str) == Some(name));
    let parameters = functions
        .next()
        .and_then(|function| function.get("parameters"));
    let properties = parameters.and_then(|parameters| parameters.get("properties"));
    let may_convert = bare_boolean.is_some()
        && functions.next().is_none()
        && parameters.is_some_and(|parameters| {
            simple_boolean_schema(parameters)
                && parameters.get("type").is_none_or(|kind| kind == "object")
        });
    let mut fields = body
        .strip_suffix("</function>\n")
        .or_else(|| body.strip_suffix("</function>\r\n"))
        .ok_or_else(malformed)?;
    let mut arguments = Map::new();
    let mut candidates = Vec::new();
    while !fields.is_empty() {
        let parameter = fields.strip_prefix("<parameter=").ok_or_else(malformed)?;
        let (key, value) = header(parameter).ok_or_else(malformed)?;
        let (value, remainder) = value.split_once("\n</parameter>").ok_or_else(malformed)?;
        let value = value.strip_suffix('\r').unwrap_or(value);
        let property = properties.and_then(|properties| properties.get(key));
        let kind = property
            .and_then(|parameter| parameter.get("type"))
            .and_then(Value::as_str);
        let argument = parse_parameter(value, kind).unwrap_or_else(|| {
            if matches!(kind, Some("integer" | "number")) {
                eprintln!("qwenstein tool {name:?} argument {key:?}: invalid numeric value");
            }
            Value::String(value.into())
        });
        let previous = arguments.insert(key.into(), argument);
        if may_convert {
            if previous.is_some() {
                candidates.retain(|(candidate, _)| *candidate != key);
            } else if matches!(value, "True" | "False")
                && kind == Some("boolean")
                && property.is_some_and(simple_boolean_schema)
            {
                candidates.push((key, value == "True"));
            }
        }
        fields = newline(remainder).ok_or_else(malformed)?;
    }
    if let Some((mode, hits)) = bare_boolean {
        // Only a valid, closed tool block contributes to the diagnostic count.
        hits.fetch_add(candidates.len(), Ordering::Relaxed);
        if mode == BareBooleanMode::Compatible {
            for (key, value) in candidates {
                *arguments.get_mut(key).expect("parsed tool parameter") = Value::Bool(value);
            }
        }
    }
    Ok((name.into(), Value::Object(arguments)))
}

fn simple_boolean_schema(schema: &Value) -> bool {
    schema.as_object().is_some_and(|fields| {
        ![
            "$ref",
            "$dynamicRef",
            "$recursiveRef",
            "anyOf",
            "oneOf",
            "allOf",
            "enum",
            "const",
            "not",
            "if",
            "then",
            "else",
        ]
        .iter()
        .any(|key| fields.contains_key(*key))
    })
}

fn parse_parameter(text: &str, kind: Option<&str>) -> Option<Value> {
    if kind == Some("string") {
        return Some(Value::String(text.into()));
    }
    let value: Value = serde_json::from_str(text).ok()?;
    let matches_type = match kind {
        Some("integer") => value.as_number().is_some_and(is_integer),
        Some("number") => value.is_number(),
        Some("boolean") => value.is_boolean(),
        Some("object") => value.is_object(),
        Some("array") => value.is_array(),
        _ => true,
    };
    (matches_type && finite_numbers(&value)).then_some(value)
}

fn is_integer(number: &Number) -> bool {
    let raw = number.as_str();
    let (coefficient, exponent) =
        raw.split_once(['e', 'E'])
            .map_or((raw, 0), |(coefficient, exponent)| {
                let limit = if exponent.starts_with('-') {
                    i64::MIN
                } else {
                    i64::MAX
                };
                (coefficient, exponent.parse::<i64>().unwrap_or(limit))
            });
    let digits = coefficient.bytes().filter(u8::is_ascii_digit);
    if digits.clone().all(|digit| digit == b'0') {
        return true;
    }
    let trailing_zeros = digits.rev().take_while(|&digit| digit == b'0').count();
    let fractional = coefficient
        .split_once('.')
        .map_or(0, |(_, part)| part.len());
    exponent >= fractional as i64 - trailing_zeros as i64
}

fn finite_numbers(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
        Value::Array(items) => items.iter().all(finite_numbers),
        Value::Object(properties) => properties.values().all(finite_numbers),
        _ => true,
    }
}

fn newline(text: &str) -> Option<&str> {
    text.strip_prefix('\n')
        .or_else(|| text.strip_prefix("\r\n"))
}

fn header(text: &str) -> Option<(&str, &str)> {
    text.match_indices('>').find_map(|(index, _)| {
        newline(&text[index + 1..]).map(|remainder| (&text[..index], remainder))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bare_boolean_requires_unambiguous_function_parameter_and_value() {
        let schema = |parameter| {
            json!({"type":"function","function":{"name":"step","parameters":{
                "type":"object", "properties":{"value":parameter}
            }}})
        };
        let boolean = json!({"type":"boolean"});
        let tools = [schema(boolean.clone())];
        let hits = AtomicUsize::new(0);
        let parse = |markup: &str, tools: &[Value]| {
            let mode = Some((BareBooleanMode::Compatible, &hits));
            (
                parse_tool(markup, tools, None),
                parse_tool(markup, tools, mode),
            )
        };
        let markup = |name, value| {
            format!("\n<function={name}>\n<parameter=value>\n{value}\n</parameter>\n</function>\n")
        };
        let (strict, compatible) = parse(&markup("step", "True"), &tools);
        assert_eq!(strict.unwrap().1["value"], "True");
        assert_eq!(compatible.unwrap().1["value"], true);
        assert_eq!(hits.swap(0, Ordering::Relaxed), 1);
        for value in [
            "true",
            "false",
            "TRUE",
            "false ",
            " True",
            "True ",
            "\"True\"",
            "1",
            "0",
            "null",
            "None",
            "85e0641271",
            "[true]",
            "{\"value\":true}",
        ] {
            let (strict, compatible) = parse(&markup("step", value), &tools);
            assert_eq!(strict.unwrap(), compatible.unwrap(), "{value:?}");
        }
        for definition in [
            json!({"type":"string"}),
            json!({}),
            json!({"type":["boolean"]}),
        ] {
            let (strict, compatible) = parse(&markup("step", "False"), &[schema(definition)]);
            assert_eq!(strict.unwrap(), compatible.unwrap());
        }
        for (key, constraint) in [
            ("$ref", json!("#/$defs/t")),
            ("allOf", json!([{}])),
            ("anyOf", json!([{}])),
            ("oneOf", json!([{}])),
            ("enum", json!([true, false])),
            ("const", json!(false)),
            ("const", Value::Null),
        ] {
            let mut constrained = boolean.clone();
            constrained[key] = constraint.clone();
            let (strict, compatible) = parse(&markup("step", "False"), &[schema(constrained)]);
            assert_eq!(strict.unwrap(), compatible.unwrap(), "property {key}");
            let mut root = schema(boolean.clone());
            root["function"]["parameters"][key] = constraint;
            let (strict, compatible) = parse(&markup("step", "False"), &[root]);
            assert_eq!(strict.unwrap(), compatible.unwrap(), "parameters {key}");
        }
        for definitions in [&[][..], &[tools[0].clone(), tools[0].clone()][..]] {
            let (strict, compatible) = parse(&markup("step", "False"), definitions);
            assert_eq!(strict.unwrap(), compatible.unwrap());
        }
        let (strict, compatible) = parse(&markup("other", "True"), &tools);
        assert_eq!(strict.unwrap(), compatible.unwrap());
        for (first, last) in [("True", "False"), ("True", "false"), ("true", "True")] {
            let duplicate = format!(
                "\n<function=step>\n<parameter=value>\n{first}\n</parameter>\n<parameter=value>\n{last}\n</parameter>\n</function>\n"
            );
            let (strict, compatible) = parse(&duplicate, &tools);
            assert_eq!(strict.unwrap(), compatible.unwrap());
        }
        let mut nested = schema(boolean.clone());
        nested["function"]["parameters"]["properties"] =
            json!({"object":{"type":"object","properties":{"value":boolean}}});
        let (strict, compatible) = parse(&markup("step", "True"), &[nested]);
        assert_eq!(strict.unwrap(), compatible.unwrap());
        let malformed = "\n<function=step>\n<parameter=value>\nTrue\n</parameter>\nnot a parameter\n</function>\n";
        let (strict, compatible) = parse(malformed, &tools);
        assert!(strict.is_err() && compatible.is_err());
        assert_eq!(hits.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn tool_argument_numbers_follow_the_request_schema() {
        for kind in [None, Some("string"), Some("number"), Some("integer")] {
            let tools = kind
                .map(|kind| {
                    json!({
                        "type": "function",
                        "function": {"name": "registry_tags", "parameters": {
                            "properties": {"middle": {"type": kind}}
                        }}
                    })
                })
                .into_iter()
                .collect::<Vec<_>>();
            for text in [
                "85e0641271",
                "1e400",
                "007",
                "0x1F",
                "NaN",
                "-0",
                "12345678901234567890",
            ] {
                let markup = format!(
                    "\n<function=registry_tags>\n<parameter=middle>\n{text}\n</parameter>\n</function>\n"
                );
                let (_, args) = parse_tool(&markup, &tools, None).unwrap();
                let value = &args["middle"];
                match (kind, text) {
                    (Some("string"), _) => assert_eq!(value.as_str(), Some(text)),
                    (_, "-0") => assert_eq!(value.as_f64(), Some(0.0)),
                    (_, "12345678901234567890") => assert_eq!(value.to_string(), text),
                    _ => assert_eq!(value.as_str(), Some(text)),
                }
            }
        }
    }

    #[test]
    fn tool_argument_types_preserve_text_and_accept_matching_json() {
        for (kind, text, expected) in [
            ("string", "  007\n", json!("  007\n")),
            ("boolean", "true", json!(true)),
            ("boolean", "1", json!("1")),
            ("object", "{\"n\":7}", json!({"n": 7})),
            ("object", "[]", json!("[]")),
            ("object", "{\"n\":1e400}", json!("{\"n\":1e400}")),
            ("array", "[true,7]", json!([true, 7])),
            ("array", "[NaN]", json!("[NaN]")),
            ("number", "true", json!("true")),
            (
                "integer",
                "100.0e-2",
                serde_json::from_str("100.0e-2").unwrap(),
            ),
            ("integer", "10.1e-1", json!("10.1e-1")),
            ("integer", "9007199254740992.1", json!("9007199254740992.1")),
        ] {
            let actual = parse_parameter(text, Some(kind)).unwrap_or_else(|| json!(text));
            assert_eq!(actual, expected, "{kind} {text}");
        }
    }
}
