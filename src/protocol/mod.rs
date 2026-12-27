use crate::gguf::Model;
use std::io;
use tiktoken_rs::CoreBPE;

#[cfg(feature = "runtime")]
pub(crate) mod agent_api;
mod chat;
mod response;

pub use chat::{ChatOptions, ReasoningEffort};
#[cfg(feature = "runtime")]
pub(crate) use response::{BareBooleanMode, ResponseTokenCounts};
pub use response::{
    Delta, FinishReason, ParsedResponse, ResponseParser, ResponseStart, ToolCall, Usage,
};

const BASE_TOKENS: u32 = 248_044;
const END_OF_TEXT: u32 = 248_044;
const IM_START: u32 = 248_045;
const IM_END: u32 = 248_046;
const TOOL_OPEN: u32 = 248_058;
const TOOL_CLOSE: u32 = 248_059;
const THINK_OPEN: u32 = 248_068;
const THINK_CLOSE: u32 = 248_069;
const CONTROLS: [(u32, &str); 7] = [
    (END_OF_TEXT, "<|endoftext|>"),
    (IM_START, "<|im_start|>"),
    (IM_END, "<|im_end|>"),
    (TOOL_OPEN, "<tool_call>"),
    (TOOL_CLOSE, "</tool_call>"),
    (THINK_OPEN, "<think>"),
    (THINK_CLOSE, "</think>"),
];

// Qwen4's pre-tokenization pattern from the pinned tokenizer contract.
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub struct Tokenizer {
    bpe: CoreBPE,
    tools: chat::ToolGuide,
}

impl Tokenizer {
    pub fn from_model(model: &mut Model) -> io::Result<Self> {
        let source = model.tokenizer_source()?;
        for (id, control) in CONTROLS {
            if source.tokens[id as usize] != control || source.types[id as usize] != 3 {
                return Err(invalid_data(format!(
                    "invalid GGUF control {control} at ID {id}"
                )));
            }
        }
        let mut reverse = [None; 324];
        let mut escaped = 256;
        for byte in 0..=u8::MAX {
            let codepoint = match byte {
                0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => byte as usize,
                _ => {
                    let index = escaped;
                    escaped += 1;
                    index
                }
            };
            reverse[codepoint] = Some(byte);
        }
        let ordinary = source.tokens[..BASE_TOKENS as usize]
            .iter()
            .enumerate()
            .map(|(rank, token)| {
                if source.types[rank] != 1 || token.is_empty() {
                    return Err(invalid_data(format!("invalid ordinary GGUF token {rank}")));
                }
                let bytes = token
                    .chars()
                    .map(|ch| {
                        reverse.get(ch as usize).copied().flatten().ok_or_else(|| {
                            invalid_data(format!("invalid byte encoding at rank {rank}"))
                        })
                    })
                    .collect::<io::Result<Vec<_>>>()?;
                Ok((bytes, rank as u32))
            })
            .collect::<io::Result<_>>()?;
        let specials = source
            .tokens
            .into_iter()
            .enumerate()
            .skip(BASE_TOKENS as usize)
            .filter_map(|(id, token)| match source.types[id] {
                3 => Some((token, id as u32)),
                5 => Some((format!("<|reserved_token_{id}|>"), id as u32)),
                _ => None,
            })
            .collect();
        let bpe = CoreBPE::new(ordinary, specials, PATTERN)
            .map_err(|error| invalid_data(format!("Qwen4 BPE initialization: {error}")))?;
        Ok(Self {
            bpe,
            tools: chat::ToolGuide::from_template(&source.template)?,
        })
    }

    /// Encode ordinary text, including literal spellings of control tags.
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_ordinary(text)
    }

    /// Decode exact bytes. A single token may contain only part of a UTF-8 character.
    pub fn decode_bytes(&self, ids: &[u32]) -> io::Result<Vec<u8>> {
        self.bpe
            .decode_bytes(ids)
            .map_err(|error| invalid_data(error.to_string()))
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests;
