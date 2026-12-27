//! Capture raw greedy IDs with the same session operations as the cold HTTP path.

use super::Session;
use crate::gguf::Model;
use crate::{
    chat_wire::{ChatRequest, CompletionMeta},
    protocol::{Delta, ParsedResponse, ResponseParser, Tokenizer},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::{
    env, fs,
    io::{self, BufWriter, Write},
    path::PathBuf,
};

const CAPACITY: u32 = 4096;
const MODEL: &str = "qwen4-local";
type LogitPair = [(u32, f32); 2];

fn capture(
    tokenizer: &Tokenizer,
    step: &Value,
    request: &ChatRequest<'_>,
    prompt_tokens: usize,
    mut next: impl FnMut(Option<u32>) -> io::Result<Option<(u32, Option<LogitPair>)>>,
) -> io::Result<Value> {
    let key = step["id"]
        .as_str()
        .ok_or_else(|| io::Error::other("missing step ID"))?;
    let mut parser = ResponseParser::new(tokenizer, key, request.response_start, prompt_tokens)
        .with_tools(request.tools.unwrap_or_default());
    let mut generated = Vec::new();
    let mut top = Vec::new();
    let mut deltas = Vec::new();
    let mut parser_error = None;
    let mut finished = false;
    for _ in 0..request.max_tokens {
        let Some((id, pair)) = next(generated.last().copied())? else {
            parser_error = Some("no committed token before parser finish".to_string());
            break;
        };
        generated.push(id);
        top.extend(pair);
        match parser.push(&[id]) {
            Ok(events) => {
                finished = events
                    .iter()
                    .any(|event| matches!(event, Delta::Finished(..)));
                deltas.extend(events);
                if finished {
                    break;
                }
            }
            Err(error) => {
                parser_error = Some(error.to_string());
                break;
            }
        }
    }
    if !finished && parser_error.is_none() {
        match parser.finish_budget() {
            Ok(events) => deltas.extend(events),
            Err(error) => parser_error = Some(error.to_string()),
        }
    }
    let reply = if parser_error.is_none() {
        let meta = CompletionMeta {
            request_id: key,
            model: MODEL,
            created: 0,
        };
        let parsed = meta.response(&ParsedResponse::from_deltas(deltas)?);
        parsed["choices"][0].clone()
    } else {
        Value::Null
    };
    Ok(
        json!({"generated_ids": generated, "top_two": top, "reply": reply, "parser_error": parser_error}),
    )
}

fn required_path(key: &str) -> io::Result<PathBuf> {
    env::var_os(key)
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other(format!("set {key}")))
}

#[test]
#[ignore = "requires pinned GGUF, CUDA and a pre-frozen agent panel"]
fn c1_capture_arm() -> io::Result<()> {
    let arm = env::var("QWENSTEIN_C1_ARM").map_err(io::Error::other)?;
    let a = required_path("QWEN_SHARD1")?;
    let b = required_path("QWEN_SHARD2")?;
    let panel_bytes = fs::read(required_path("QWENSTEIN_C1_PANEL")?)?;
    let receipt: Value = serde_json::from_slice(&fs::read(required_path("QWENSTEIN_C1_INPUTS")?)?)?;
    let panel_sha = format!("{:x}", Sha256::digest(&panel_bytes));
    if receipt["panel_sha256"] != panel_sha {
        return Err(io::Error::other("freeze receipt panel hash mismatch"));
    }
    let panel: Value = serde_json::from_slice(&panel_bytes)?;
    let steps = panel["steps"]
        .as_array()
        .ok_or_else(|| io::Error::other("missing steps"))?;
    let inputs = receipt["steps"]
        .as_array()
        .ok_or_else(|| io::Error::other("missing frozen inputs"))?;
    if steps.len() < 100 || steps.len() != inputs.len() {
        return Err(io::Error::other(
            "panel and freeze receipt need the same 100 or more steps",
        ));
    }
    let mut out = BufWriter::new(fs::File::create_new(required_path("QWENSTEIN_C1_OUTPUT")?)?);
    let mut run =
        |tokenizer: &Tokenizer,
         execute: &mut dyn FnMut(&Value, &ChatRequest<'_>, &[u32]) -> io::Result<Value>| {
            for (step, input) in steps.iter().zip(inputs) {
                let request = ChatRequest::parse(&step["request"], MODEL)?;
                let ids =
                    tokenizer.encode_chat(request.messages, request.tools, request.options)?;
                let prompt_hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&ids)?));
                if step["id"] != input["id"]
                    || input["ids_sha256"] != prompt_hash
                    || ids.is_empty()
                    || request.max_tokens > 256
                    || ids.len() + request.max_tokens > CAPACITY as usize
                {
                    return Err(io::Error::other(format!(
                        "invalid frozen input {}",
                        step["id"]
                    )));
                }
                let mut result = execute(step, &request, &ids)?;
                result["id"] = step["id"].clone();
                result["request_sha256"] = step["request_sha256"].clone();
                result["engine"] = json!(arm);
                result["panel_sha256"] = json!(panel_sha);
                result["prompt_sha256"] = json!(prompt_hash);
                serde_json::to_writer(&mut out, &result)?;
                out.write_all(b"\n")?;
                out.flush()?;
            }
            Ok(())
        };

    match arm.as_str() {
        "qwenstein" => {
            let mut model = Model::open(&a, &b)?;
            let tokenizer = Tokenizer::from_model(&mut model)?;
            let model = Arc::new(model);
            // The Arc holds both GGUF files open for the life of the mapped session.
            let weights = unsafe { model.map_weights()? };
            let profile = required_path("QWENSTEIN_ENGINE_PROFILE_FILE")?;
            let adapt = match env::var("QWENSTEIN_C1_ADAPT").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(env::VarError::NotPresent) => false,
                _ => return Err(io::Error::other("QWENSTEIN_C1_ADAPT expects 0 or 1")),
            };
            let mut session = Session::load_server(
                Arc::clone(&model),
                &weights,
                CAPACITY,
                false,
                Some(&profile),
                adapt,
            )?;
            run(&tokenizer, &mut |step, request, ids| {
                session.reset()?;
                session.with_active_workers(|session| {
                    capture(&tokenizer, step, request, ids.len(), |previous| {
                        let id = match previous {
                            None => session.prefill_prompt(ids, || Ok(()))?,
                            Some(id) => session.step_greedy(id)?,
                        };
                        Ok(Some((id, None)))
                    })
                })
            })
        }
        "llama-cuda" => {
            let mut model = Model::open(&a, &b)?;
            let tokenizer = Tokenizer::from_model(&mut model)?;
            let raw = fs::read_to_string(required_path("QWENSTEIN_C1_REFERENCE")?)?;
            let rows = raw
                .lines()
                .map(serde_json::from_str::<Value>)
                .collect::<Result<Vec<_>, _>>()?;
            if rows.len() != steps.len() {
                return Err(io::Error::other(
                    "reference capture has the wrong step count",
                ));
            }
            let mut replay = rows.into_iter().zip(inputs);
            run(&tokenizer, &mut |step, request, ids| {
                let (row, input) = replay
                    .next()
                    .ok_or_else(|| io::Error::other("missing reference step"))?;
                if row["id"] != step["id"]
                    || row["panel_sha256"] != panel_sha
                    || row["prompt_sha256"] != input["ids_sha256"]
                {
                    return Err(io::Error::other("reference capture input binding mismatch"));
                }
                let generated: Vec<u32> = serde_json::from_value(row["generated_ids"].clone())?;
                if generated.is_empty() || generated.len() > request.max_tokens {
                    return Err(io::Error::other("invalid reference decode length"));
                }
                let mut tokens = generated.into_iter();
                capture(&tokenizer, step, request, ids.len(), |_| {
                    Ok(tokens.next().map(|id| (id, None)))
                })
            })
        }
        _ => Err(io::Error::other(
            "QWENSTEIN_C1_ARM is unavailable in this build",
        )),
    }
}
