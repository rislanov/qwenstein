use super::{Tokenizer, invalid_data, invalid_input};
use serde_json::{Number, Value, json};
use std::borrow::Cow;
use std::fmt::Write;
use std::io;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

#[derive(Clone, Copy, Debug)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
        }
    }
}

impl ChatOptions {
    pub(crate) fn effort(self) -> io::Result<ReasoningEffort> {
        use ReasoningEffort::*;
        match (self.enable_thinking, self.reasoning_effort) {
            (Some(true), Some(Off)) | (Some(false), Some(Low | High | XHigh)) => {
                Err(invalid_input("conflicting Qwen4 thinking settings"))
            }
            (Some(false), _) => Ok(Off),
            (_, effort) => Ok(effort.unwrap_or(High)),
        }
    }
}

pub(super) struct ToolGuide {
    introduction: String,
    example_intro: String,
    example_body: String,
}

impl ToolGuide {
    pub(super) fn from_template(template: &str) -> io::Result<Self> {
        // Read three pinned literals from the GGUF asset. The compatibility
        // template itself cannot preserve the encoder's tokenizer boundaries.
        let literal = |prefix: &str| {
            template
                .split("{{- '")
                .skip(1)
                .find(|fragment| fragment.starts_with(prefix))
                .and_then(|fragment| fragment.split_once("' -}}"))
                .map(|(text, _)| text.replace(r"\n", "\n"))
                .ok_or_else(|| invalid_data("missing pinned Qwen4 tool guide literal"))
        };
        let example = literal(r"<tool_call>\n<function={function-name}>")?;
        let example_body = example
            .strip_prefix("<tool_call>\n")
            .and_then(|text| text.strip_suffix("</tool_call>"))
            .ok_or_else(|| invalid_data("invalid pinned Qwen4 tool guide example"))?;
        Ok(Self {
            introduction: literal(r"# Tools\n")?,
            example_intro: literal(r"</tools>\n")?,
            example_body: example_body.into(),
        })
    }
}

impl Tokenizer {
    #[cfg(feature = "runtime")]
    pub(crate) fn is_chat_end(token: u32) -> bool {
        token == super::IM_END
    }

    /// Render a text conversation while preserving every Qwen4 segment boundary.
    pub fn encode_chat(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: ChatOptions,
    ) -> io::Result<Vec<u32>> {
        self.encode_chat_with_prefix(messages, tools, options, None, false)
            .map(|(ids, _, _)| ids)
    }

    /// Return the ends of the tool preamble and leading instruction messages.
    pub(crate) fn encode_chat_with_prefix(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        options: ChatOptions,
        text_memo: Option<&mut (usize, String, Vec<u32>)>,
        measure_tokenizer: bool,
    ) -> io::Result<(Vec<u32>, [usize; 2], Duration)> {
        use ReasoningEffort::*;
        let effort = match options.effort()? {
            Off => "off",
            Low => "low",
            High => "high",
            XHigh => "xhigh",
        };
        let mut out = Prompt {
            tokenizer: self,
            ids: Vec::new(),
            text_memo,
            tokenization: measure_tokenizer.then_some(Duration::ZERO),
        };
        out.control("<|im_start|>system\n");
        out.text(&format!("Reasoning effort is set to {effort}."));
        if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
            out.control("\n\n");
            out.tool_guide(tools)?;
        }
        out.control("<|im_end|>\n");
        let tool_end = out.ids.len();
        let mut system_end = tool_end;
        let mut leading = true;

        let last_user = (!options.preserve_thinking)
            .then(|| {
                messages
                    .iter()
                    .rposition(|message| message["role"] == "user")
            })
            .flatten();
        let mut latest_calls = &[][..];
        let mut remaining = messages.iter().enumerate().peekable();
        while let Some((index, message)) = remaining.next() {
            let role = message["role"].as_str();
            leading &= matches!(role, Some("system" | "developer"));
            match role {
                Some("system" | "developer") => {
                    out.turn("system", &message["content"])?;
                    if leading {
                        system_end = out.ids.len();
                    }
                }
                Some("user") => out.turn("user", &message["content"])?,
                Some("assistant") => {
                    latest_calls = match &message["tool_calls"] {
                        Value::Array(calls) => calls.as_slice(),
                        Value::Null => &[],
                        _ => return Err(invalid_input("assistant tool_calls must be an array")),
                    };
                    let reasoning = if last_user.is_some_and(|last| index < last) {
                        &Value::Null
                    } else {
                        message
                            .get("reasoning_content")
                            .unwrap_or(&message["reasoning"])
                    };
                    out.assistant(&message["content"], reasoning, latest_calls)?;
                }
                Some("tool") => {
                    let mut run = vec![message];
                    while remaining
                        .peek()
                        .is_some_and(|(_, next)| next["role"] == "tool")
                    {
                        run.push(remaining.next().unwrap().1);
                    }
                    reorder_results(&mut run, latest_calls);
                    for tool in run {
                        out.turn("tool", &tool["content"])?;
                    }
                }
                role => {
                    return Err(invalid_input(format!(
                        "unsupported Qwen4 message role {role:?}"
                    )));
                }
            }
        }
        if options.add_generation_prompt {
            out.control("<|im_start|>assistant\n");
            out.control("<think>");
            if effort == "off" {
                out.control("</think>");
            }
        }
        Ok((
            out.ids,
            [tool_end, system_end],
            out.tokenization.unwrap_or_default(),
        ))
    }
}

fn reorder_results(run: &mut [&Value], calls: &[Value]) {
    let matched = run
        .iter()
        .map(|&message| {
            let id = id_text(message.get("tool_call_id").or_else(|| message.get("id"))?)?;
            let position = calls
                .iter()
                .position(|call| id_text(&call["id"]).as_deref() == Some(&id))?;
            Some((position, message))
        })
        .collect::<Option<Vec<_>>>();
    if let Some(mut matched) = matched {
        matched.sort_by_key(|(position, _)| *position);
        for (entry, (_, message)) in run.iter_mut().zip(matched) {
            *entry = message;
        }
    }
}

fn id_text(value: &Value) -> Option<Cow<'_, str>> {
    match value {
        Value::String(text) => Some(Cow::Borrowed(text)),
        Value::Number(_) => python_json(value).ok().map(Cow::Owned),
        Value::Bool(true) => Some(Cow::Borrowed("True")),
        Value::Bool(false) => Some(Cow::Borrowed("False")),
        _ => None,
    }
}

struct Prompt<'a, 'b> {
    tokenizer: &'a Tokenizer,
    ids: Vec<u32>,
    text_memo: Option<&'b mut (usize, String, Vec<u32>)>,
    tokenization: Option<Duration>,
}

impl Prompt<'_, '_> {
    fn control(&mut self, text: &str) {
        let started = self.tokenization.map(|_| Instant::now());
        self.ids
            .extend(self.tokenizer.bpe.encode_with_special_tokens(text));
        if let Some(started) = started {
            *self.tokenization.as_mut().unwrap() += started.elapsed();
        }
    }

    fn text(&mut self, text: &str) {
        let started = self.tokenization.map(|_| Instant::now());
        self.memoized_text(text);
        if let Some(started) = started {
            *self.tokenization.as_mut().unwrap() += started.elapsed();
        }
    }

    fn memoized_text(&mut self, text: &str) {
        // Text runs are encoded independently. A long unchanged run can reuse
        // its IDs without changing template boundaries or the cache match.
        let Some((limit, saved_text, saved_ids)) = self
            .text_memo
            .as_deref_mut()
            .filter(|(limit, _, _)| text.len() >= 4096 && text.len() <= *limit)
        else {
            self.ids.extend(self.tokenizer.encode_text(text));
            return;
        };
        if saved_text == text {
            self.ids.extend_from_slice(saved_ids);
            return;
        }
        let ids = self.tokenizer.encode_text(text);
        if text.len() >= saved_text.len()
            && text.len() + ids.capacity() * size_of::<u32>() <= *limit
        {
            *saved_text = String::new();
            *saved_ids = Vec::new();
            saved_text.push_str(text);
            *saved_ids = ids;
            self.ids.extend_from_slice(saved_ids);
        } else {
            self.ids.extend(ids);
        }
    }

    fn turn(&mut self, role: &str, content: &Value) -> io::Result<()> {
        self.control(&format!("<|im_start|>{role}\n"));
        for text in content_parts(content)? {
            self.text(&text);
        }
        self.control(if role == "tool" {
            "\n<|im_end|>\n"
        } else {
            "<|im_end|>\n"
        });
        Ok(())
    }

    fn assistant(&mut self, content: &Value, reasoning: &Value, calls: &[Value]) -> io::Result<()> {
        self.control("<|im_start|>assistant\n");
        self.control("<think>");
        self.text(reasoning_text(reasoning)?.trim_matches(python_whitespace));
        self.control("</think>");

        let parts = content_parts(content)?;
        let start = parts
            .iter()
            .position(|text| !text.trim_matches(python_whitespace).is_empty());
        let end = parts
            .iter()
            .rposition(|text| !text.trim_matches(python_whitespace).is_empty());
        if let (Some(start), Some(end)) = (start, end) {
            for (index, part) in parts.iter().enumerate().take(end + 1).skip(start) {
                let mut text = part.as_ref();
                if index == start {
                    text = text.trim_start_matches(python_whitespace);
                }
                if index == end {
                    text = text.trim_end_matches(python_whitespace);
                }
                self.text(text);
            }
        }
        for call in calls {
            self.control("<tool_call>\n");
            self.text(&tool_body(call)?);
            self.control("</tool_call>");
        }
        self.control("<|im_end|>");
        self.control("\n");
        Ok(())
    }

    fn tool_guide(&mut self, tools: &[Value]) -> io::Result<()> {
        let guide = &self.tokenizer.tools;
        self.control(&guide.introduction);
        for tool in tools {
            if !tool.is_object() {
                return Err(invalid_input("Qwen4 tool definitions must be JSON objects"));
            }
            let function = tool.get("function");
            let schema = if tool["type"] == "function" && function.is_some() {
                Cow::Borrowed(tool)
            } else {
                Cow::Owned(json!({ "type": "function", "function": function.unwrap_or(tool) }))
            };
            self.text(&python_json(&schema)?);
            self.control("\n");
        }
        self.control(&guide.example_intro);
        self.control("<tool_call>\n");
        self.text(&guide.example_body);
        self.control("</tool_call>");
        Ok(())
    }
}

fn content_parts(content: &Value) -> io::Result<Vec<Cow<'_, str>>> {
    match content {
        Value::Null => Ok(Vec::new()),
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part {
                Value::String(text) => Ok(Cow::Borrowed(text.as_str())),
                Value::Object(_) if part["type"] == "text" => text_part(part).map(Cow::Borrowed),
                _ => Err(invalid_input("Qwen4 text mode requires text content parts")),
            })
            .collect(),
        value => Ok(vec![as_text(value)?]),
    }
}

fn text_part(part: &Value) -> io::Result<&str> {
    match part.get("text") {
        Some(Value::String(text)) => Ok(text),
        None => Ok(""),
        _ => Err(invalid_input("Qwen4 text part must contain a string")),
    }
}

fn reasoning_text(reasoning: &Value) -> io::Result<Cow<'_, str>> {
    match reasoning {
        Value::Null => Ok(Cow::Borrowed("")),
        Value::Array(parts) => {
            let mut result = String::new();
            for part in parts {
                if part.is_object() && (part["type"].is_null() || part["type"] == "text") {
                    result.push_str(text_part(part)?);
                } else {
                    result.push_str(&as_text(part)?);
                }
            }
            Ok(Cow::Owned(result))
        }
        value => as_text(value),
    }
}

fn python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\x1c'..='\x1f').contains(&ch)
}

fn tool_body(call: &Value) -> io::Result<String> {
    if !call.is_object() {
        return Err(invalid_input("Qwen4 tool call must be an object"));
    }
    let fields = if call["function"].is_object() {
        &call["function"]
    } else {
        call
    };
    let name = fields
        .get("name")
        .map(|name| {
            name.as_str()
                .ok_or_else(|| invalid_input("tool name must be a string"))
        })
        .transpose()?
        .unwrap_or("");
    let mut body = format!("<function={name}>\n");
    let arguments = &fields["arguments"];
    let parsed: Value;
    let arguments = if let Value::String(text) = arguments {
        let text = text.trim_matches(python_whitespace);
        if text.is_empty() {
            &Value::Null
        } else {
            parsed = serde_json::from_str(text)
                .map_err(|err| invalid_input(format!("invalid tool arguments: {err}")))?;
            if parsed.is_null() {
                return Err(invalid_input(
                    "tool arguments JSON must be an object or array of objects",
                ));
            }
            &parsed
        }
    } else {
        arguments
    };
    let objects = match arguments {
        Value::Object(_) => std::slice::from_ref(arguments),
        Value::Array(objects) => objects.as_slice(),
        Value::Null => &[],
        _ => {
            return Err(invalid_input(
                "tool arguments must be an object or array of objects",
            ));
        }
    };
    for object in objects {
        let object = object
            .as_object()
            .ok_or_else(|| invalid_input("tool argument array entries must be objects"))?;
        for (key, value) in object {
            let text = as_text(value)?;
            write!(body, "<parameter={key}>\n{text}\n</parameter>\n").unwrap();
        }
    }
    body.push_str("</function>\n");
    Ok(body)
}

fn as_text(value: &Value) -> io::Result<Cow<'_, str>> {
    match value {
        Value::String(text) => Ok(Cow::Borrowed(text)),
        _ => python_json(value).map(Cow::Owned),
    }
}

fn python_json(value: &Value) -> io::Result<String> {
    let mut output = String::new();
    write_json(value, &mut output)?;
    Ok(output)
}

fn write_json(value: &Value, output: &mut String) -> io::Result<()> {
    match value {
        Value::Object(fields) => {
            output.push('{');
            for (index, (key, value)) in fields.iter().enumerate() {
                if index != 0 {
                    output.push_str(", ");
                }
                output.push_str(&serde_json::to_string(key).unwrap());
                output.push_str(": ");
                write_json(value, output)?;
            }
            output.push('}');
        }
        Value::Array(values) => {
            output.push('[');
            for (index, item) in values.iter().enumerate() {
                if index != 0 {
                    output.push_str(", ");
                }
                write_json(item, output)?;
            }
            output.push(']');
        }
        Value::Number(number) => {
            let raw = number.to_string();
            if raw.contains(['.', 'e', 'E']) {
                let number = number
                    .as_f64()
                    .and_then(Number::from_f64)
                    .ok_or_else(|| invalid_input("non-finite JSON number"))?;
                // JSON's shortest-roundtrip conversion uses ties-to-even like Python.
                let repr = number.to_string();
                if let Some((significand, exponent)) = repr.split_once('e') {
                    let exponent: i32 = exponent.parse().unwrap();
                    write!(output, "{significand}e{exponent:+03}").unwrap();
                } else {
                    // Python uses exponential notation below 1e-4. The JSON
                    // formatter also renders the exponent -5 in fixed form.
                    let (sign, magnitude) = repr
                        .strip_prefix('-')
                        .map_or(("", repr.as_str()), |n| ("-", n));
                    if let Some(fraction) = magnitude.strip_prefix("0.0000")
                        && let Some(first) = fraction.find(|ch| ch != '0')
                    {
                        let exponent = -(5 + first as i32);
                        let digits = &fraction[first..];
                        output.push_str(sign);
                        output.push_str(&digits[..1]);
                        if digits.len() > 1 {
                            output.push('.');
                            output.push_str(&digits[1..]);
                        }
                        write!(output, "e{exponent:+03}").unwrap();
                    } else {
                        output.push_str(&repr);
                    }
                }
            } else {
                output.push_str(if raw == "-0" { "0" } else { &raw });
            }
        }
        atom => output.push_str(&atom.to_string()),
    }
    Ok(())
}
