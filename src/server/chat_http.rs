use crate::chat_wire::{ChatRequest, CompletionMeta};
use crate::protocol::{Delta, ParsedResponse, ResponseParser, Tokenizer};
use crate::protocol::{
    ResponseTokenCounts,
    agent_api::{self, AgentApi, AgentEvents, AgentFormat},
};
use crate::{gguf::Model, runtime::Session};
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{HTTPVersion, Header, Method, Request, Response, Server};

const MODEL_ID: &str = "qwen4-local";
const BODY_LIMIT: u64 = 8 * 1024 * 1024;

#[path = "server.rs"]
mod server;
pub use server::{ServeMode, serve_with_mode};

#[derive(Default)]
struct TurnSlot {
    owner: Option<String>,
    bare_boolean: crate::protocol::BareBooleanMode,
    boolean_prefix_checkpoint: bool,
    prompt_cache: bool,
    text_memo: Option<(usize, String, Vec<u32>)>,
    last_response: Option<Instant>,
    agent_api: bool,
    committed_turns: u64,
    replay_digest: bool,
}

#[derive(Default)]
struct RequestTiming {
    started: Option<Instant>,
    prefill: std::cell::Cell<Duration>,
    first_token: std::cell::Cell<Option<Duration>>,
    decode: std::cell::Cell<Duration>,
    decode_steps: std::cell::Cell<usize>,
    first_event: std::cell::Cell<Option<Duration>>,
    sse: std::cell::Cell<Duration>,
}

#[derive(Default)]
struct Replay {
    retry: Option<(usize, u32)>,
    prediction: std::cell::Cell<Option<(usize, u32)>>,
    disconnected: std::cell::Cell<bool>,
    cached_tokens: usize,
    new_owner: Option<String>,
    advance: bool,
    capture_boolean_prefix: bool,
    boolean_converted: bool,
    shared_prefix: bool,
    prefix_cuts: [usize; 2],
    commit_chat_end: bool,
    cache_source: &'static str,
    timing: RequestTiming,
}

fn connection_closed(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
    )
}

impl Replay {
    fn stream_closed(&self) {
        // An earlier reset can first surface at Sse::start after the
        // prefill. Preserve the initial pre-stream rollback. A restored
        // prompt was already eligible before this write was attempted.
        self.disconnected
            .set(self.retry.is_some() || self.timing.first_event.get().is_some());
    }

    fn check_delivery(&self, result: io::Result<()>) -> io::Result<()> {
        if result.as_ref().is_err_and(connection_closed) {
            self.disconnected.set(true);
        }
        result
    }

    fn captures_checkpoint(&self) -> bool {
        self.advance || self.new_owner.is_some()
    }
}

fn session_key(headers: &[Header]) -> io::Result<Option<&str>> {
    let mut values = headers
        .iter()
        .filter(|header| header.field.equiv("X-Qwenstein-Session"))
        .map(|header| header.value.as_str().trim());
    let key = values.next().filter(|key| !key.is_empty());
    if values.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "X-Qwenstein-Session must occur at most once",
        ));
    }
    Ok(key)
}

fn handle(
    mut request: Request,
    tokenizer: &Tokenizer,
    session: &mut Session<'_>,
    context: usize,
    meta: &CompletionMeta<'_>,
    turns: &mut TurnSlot,
) -> io::Result<()> {
    let started = Instant::now();
    let agent_api = if turns.agent_api {
        match request.url().split('?').next() {
            Some("/v1/responses") => Some(AgentApi::Responses),
            Some("/v1/messages") => Some(AgentApi::Messages),
            Some("/v1/messages/count_tokens") => Some(AgentApi::CountTokens),
            _ => None,
        }
    } else {
        None
    };
    match (request.method(), request.url().split('?').next()) {
        (&Method::Get, Some("/v1/models")) => {
            return respond(
                request,
                200,
                json!({"object":"list", "data":[{
                    "id":MODEL_ID, "object":"model", "created":0, "owned_by":"local",
                }]}),
            );
        }
        (&Method::Post, Some("/v1/chat/completions")) => {}
        (&Method::Post, _) if agent_api.is_some() => {}
        (_, Some("/v1/models" | "/v1/chat/completions")) => {
            return respond(
                request,
                405,
                error("method not allowed", "invalid_request_error"),
            );
        }
        _ if agent_api.is_some() => {
            return respond(
                request,
                405,
                error("method not allowed", "invalid_request_error"),
            );
        }
        _ => {
            return respond(
                request,
                404,
                error("unknown endpoint", "invalid_request_error"),
            );
        }
    }

    if !request.headers().iter().any(|header| {
        header.field.equiv("Content-Type")
            && header
                .value
                .as_str()
                .split(';')
                .next()
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
    }) {
        return respond(
            request,
            415,
            error(
                "Content-Type must be application/json",
                "invalid_request_error",
            ),
        );
    }
    let mut bytes = Vec::new();
    request
        .as_reader()
        .take(BODY_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > BODY_LIMIT {
        return respond(
            request,
            413,
            error("request body exceeds 8 MiB", "invalid_request_error"),
        );
    }
    let body: Value = match serde_json::from_slice(&bytes) {
        Ok(body) => body,
        Err(error) => return bad_request(request, error),
    };
    let normalized = match agent_api
        .map(|api| agent_api::normalize(api, &body))
        .transpose()
    {
        Ok(body) => body,
        Err(cause) => return bad_request(request, cause),
    };
    let body = &body;
    let body = normalized
        .as_ref()
        .map_or(body, |normalized| &normalized.body);
    let options = match ChatRequest::parse(body, MODEL_ID) {
        Ok(options) => options,
        Err(error) => return bad_request(request, error),
    };
    let http_time = started.elapsed();
    let (prompt, boundaries, _tokenization) = match tokenizer.encode_chat_with_prefix(
        options.messages,
        options.tools,
        options.options,
        turns.text_memo.as_mut(),
        true,
    ) {
        Ok(prompt) => prompt,
        Err(error) => return bad_request(request, error),
    };
    if normalized
        .as_ref()
        .is_some_and(|request| request.stripped_billing)
    {
        eprintln!(
            "qwenstein {} removed leading Anthropic attribution block",
            meta.request_id
        );
    }
    if agent_api == Some(AgentApi::CountTokens) {
        return respond(request, 200, json!({"input_tokens":prompt.len()}));
    }
    let options = if agent_api == Some(AgentApi::Responses) && body["max_tokens"].is_null() {
        // Codex supplies no max_output_tokens. Reserve room for longer local tool
        // calls while bounding the default by the remaining context.
        ChatRequest {
            max_tokens: context.saturating_sub(prompt.len()).clamp(1, 4096),
            ..options
        }
    } else {
        options
    };
    if prompt.is_empty() || options.max_tokens > context.saturating_sub(prompt.len()) {
        return bad_request(
            request,
            "prompt and completion reservation exceed the configured context",
        );
    }
    if options.stream && request.http_version() < &HTTPVersion(1, 1) {
        return bad_request(request, "streaming requires HTTP/1.1");
    }
    let encoded = Instant::now();
    let key = match session_key(request.headers()) {
        Ok(key) => key,
        Err(error) => return bad_request(request, error),
    };
    let key = key.or_else(|| {
        normalized
            .as_ref()
            .and_then(|value| value.session.as_deref())
    });
    let replay = match server::begin(turns, session, key, &prompt, boundaries) {
        Ok(replay) => replay,
        Err(cause) if cause.kind() == io::ErrorKind::OutOfMemory => {
            return generation_failure(request, &cause);
        }
        Err(cause) => return Err(cause),
    };
    let (replay, cache_time, counts) = {
        let replay = Replay {
            timing: RequestTiming {
                started: Some(started),
                ..RequestTiming::default()
            },
            ..replay
        };
        (replay, encoded.elapsed(), std::cell::Cell::default())
    };
    let parser = ResponseParser::new(
        tokenizer,
        meta.request_id,
        options.response_start,
        prompt.len(),
    )
    .with_tools(options.tools.unwrap_or_default());
    let (mode, matches) = (turns.bare_boolean, std::sync::atomic::AtomicUsize::new(0));
    let token_digest = turns
        .replay_digest
        .then(std::cell::RefCell::<sha2::Sha256>::default);
    let parser = {
        let parser = parser.with_bare_boolean(mode, &matches);
        let parser = match &token_digest {
            Some(hash) => parser.with_token_digest(hash),
            None => parser,
        };
        if replay.timing.started.is_some() {
            parser.with_token_counts(&counts)
        } else {
            parser
        }
    };
    let outcome = complete_request(
        request,
        parser,
        session,
        &options,
        &prompt,
        meta,
        &replay,
        agent_api
            .zip(normalized.as_ref())
            .map(|(api, request)| AgentFormat { api, request }),
        &counts,
    );
    if replay.timing.started.is_some() {
        let returned = Instant::now();
        let client_gap_s = turns
            .last_response
            .replace(returned)
            .map(|last| started.duration_since(last).as_secs_f64());
        let counts = counts.get();
        if let Some(live) = &mut session.live {
            live.result(outcome.as_ref().is_ok_and(|&ok| ok), counts.generated);
        }
        let digest = token_digest.map(|hash| {
            use sha2::Digest;
            format!("{:x}", hash.into_inner().finalize())
        });
        let cache_source = if !replay.cache_source.is_empty() {
            replay.cache_source
        } else if replay.shared_prefix {
            "shared"
        } else if replay.cached_tokens > 0 {
            "active"
        } else {
            "cold"
        };
        eprintln!(
            "qwenstein request timing {}",
            json!({
                "request_id": meta.request_id,
                "completed": outcome.as_ref().is_ok_and(|&complete| complete),
                "prompt_ids": prompt.len(),
                "new_ids": prompt.len().saturating_sub(replay.cached_tokens),
                "cached_ids": replay.cached_tokens,
                "cache_source": cache_source,
                "http_parse_s": http_time.as_secs_f64(),
                "prompt_encode_s": (encoded.duration_since(started) - http_time).as_secs_f64(),
            "template_s": (encoded.duration_since(started) - http_time).saturating_sub(_tokenization).as_secs_f64(),
            "tokenization_s": _tokenization.as_secs_f64(),
                "cache_restore_s": cache_time.as_secs_f64(),
                "prefill_s": replay.timing.prefill.get().as_secs_f64(),
            "first_token_s": replay.timing.first_token.get().map(|elapsed| elapsed.as_secs_f64()),
                "ttft_s": replay.timing.first_event.get().map(|elapsed| elapsed.as_secs_f64()),
                "generated_ids": counts.generated, "reasoning_ids": counts.reasoning,
                "generated_ids_sha256": digest,
                "content_ids": counts.content,
                "decode_s": replay.timing.decode.get().as_secs_f64(),
                "decode_steps": replay.timing.decode_steps.get(),
                "sse_s": replay.timing.sse.get().as_secs_f64(),
                "request_s": returned.duration_since(started).as_secs_f64(),
                "client_gap_s": client_gap_s,
            })
        );
    }
    if mode != crate::protocol::BareBooleanMode::Strict {
        eprintln!(
            "qwenstein {}: bare_boolean mode={mode:?} matches={} completed={}",
            meta.request_id,
            matches.load(std::sync::atomic::Ordering::Relaxed),
            outcome.as_ref().is_ok_and(|&complete| complete)
        );
    }
    let replay = Replay {
        // An active turn can skip processing cuts during prefill. Match
        // the actual request boundaries when checking a cancelled retry.
        prefix_cuts: session.chat_prefix_cuts(boundaries),
        boolean_converted: mode == crate::protocol::BareBooleanMode::Compatible
            && matches.load(std::sync::atomic::Ordering::Relaxed) != 0,
        ..replay
    };
    server::finish(
        turns,
        session,
        replay,
        outcome.as_ref().is_ok_and(|&complete| complete),
    )?;
    outcome.map(|_| ())
}

fn complete_request(
    request: Request,
    parser: ResponseParser<'_>,
    session: &mut Session<'_>,
    options: &ChatRequest<'_>,
    prompt: &[u32],
    meta: &CompletionMeta<'_>,
    replay: &Replay,
    agent: Option<AgentFormat<'_>>,
    counts: &std::cell::Cell<ResponseTokenCounts>,
) -> io::Result<bool> {
    let mut agent =
        agent.map(|format| AgentEvents::new(format, meta, prompt.len(), replay.cached_tokens));
    if options.stream {
        // The prefill can fail before the first event. Keep the request
        // available for an HTTP 503 until generation has a delta to publish.
        let mut pending = Some(request);
        let mut stream = None;
        let mut payload = Vec::new();
        let run = server::generate(
            session,
            prompt,
            options.max_tokens,
            parser,
            replay,
            |deltas| {
                let write_started = replay.timing.started.map(|_| Instant::now());
                if deltas.is_empty() {
                    return stream.as_mut().map_or(Ok(()), Sse::keepalive);
                }
                if let Some(request) = pending.take() {
                    stream = Some(Sse::start(request)?);
                }
                payload.clear();
                for delta in &deltas {
                    if let Some(events) = &mut agent {
                        events.delta(&mut payload, delta, counts.get().reasoning)?;
                        continue;
                    }
                    meta.write_delta_with_cached_tokens(
                        &mut payload,
                        delta,
                        options.include_usage,
                        replay.cached_tokens,
                    )?;
                }
                if payload.is_empty() {
                    return Ok(());
                }
                stream.as_mut().unwrap().chunk(&payload)?;
                if let (Some(started), Some(write_started)) = (replay.timing.started, write_started)
                {
                    replay
                        .timing
                        .sse
                        .set(replay.timing.sse.get() + write_started.elapsed());
                    if replay.timing.first_event.get().is_none()
                        && deltas.iter().any(|delta| match delta {
                            Delta::Reasoning(text) | Delta::Content(text) => !text.is_empty(),
                            Delta::ToolCall(_) => true,
                            _ => false,
                        })
                    {
                        replay.timing.first_event.set(Some(started.elapsed()));
                    }
                }
                Ok(())
            },
        );
        let completed = run.is_ok();
        if let Err(cause) = run {
            if connection_closed(&cause) {
                replay.stream_closed();
                eprintln!(
                    "qwenstein {}: stream closed at position {}",
                    meta.request_id,
                    session.position()
                );
                return Ok(false);
            }
            eprintln!("qwenstein {}: {cause}", meta.request_id);
            if let Some(request) = pending {
                return generation_failure(request, &cause).map(|()| false);
            }
            if let Some(stream) = &mut stream {
                if let Some(events) = &mut agent {
                    payload.clear();
                    events.error(&mut payload, &cause.to_string())?;
                    stream.chunk(&payload)?;
                } else {
                    write_chat_stream_error(stream, &cause)?;
                }
            }
        }
        if let Some(request) = pending {
            stream = Some(Sse::start(request)?);
        }
        if let Some(stream) = stream {
            let sent = stream.finish();
            if completed {
                replay.check_delivery(sent)?;
            } else {
                sent?;
            }
        }
        Ok(completed)
    } else {
        let mut deltas = Vec::new();
        let run = server::generate(
            session,
            prompt,
            options.max_tokens,
            parser,
            replay,
            |batch| {
                deltas.extend(batch);
                Ok(())
            },
        );
        let body = run.and_then(|()| {
            if let Some(events) = &mut agent {
                let mut discard = io::sink();
                for delta in &deltas {
                    events.delta(&mut discard, delta, counts.get().reasoning)?;
                }
                return Ok(std::mem::take(&mut events.result));
            }
            ParsedResponse::from_deltas(deltas)
                .map(|response| meta.response_with_cached_tokens(&response, replay.cached_tokens))
        });
        match body {
            Ok(body) => {
                if replay.captures_checkpoint() {
                    // Request::respond hides a closed connection. Publish the
                    // tentative anchor only after the checked write and flush.
                    let version = request.http_version().clone();
                    let mut writer = request.into_writer();
                    replay
                        .check_delivery(write_checkpoint_completion(&mut writer, version, body))
                        .map_err(|cause| {
                            io::Error::new(
                                cause.kind(),
                                format!("plain response write failed: {cause}"),
                            )
                        })?;
                } else {
                    respond(request, 200, body)?;
                }
                if let Some(started) = replay.timing.started {
                    replay.timing.first_event.set(Some(started.elapsed()));
                }
                Ok(true)
            }
            Err(cause) => {
                eprintln!("qwenstein {}: {cause}", meta.request_id);
                generation_failure(request, &cause).map(|()| false)
            }
        }
    }
}

fn write_chat_stream_error(stream: &mut Sse, cause: &io::Error) -> io::Result<()> {
    let failure = generation_error(cause).1;
    stream.chunk(format!("data: {failure}\n\n").as_bytes())
}

fn generate_tokens<F: FnMut(Vec<Delta>) -> io::Result<()>>(
    session: &mut Session<'_>,
    limit: usize,
    mut parser: ResponseParser<'_>,
    mut publish: F,
    first_token: impl FnOnce(&mut Session<'_>, &mut F) -> io::Result<u32>,
    before_finish: impl FnOnce(&mut Session<'_>, u32) -> io::Result<()>,
) -> io::Result<()> {
    let mut token = first_token(session, &mut publish)?;
    for index in 0..limit {
        let deltas = parser.push(&[token])?;
        let finished = deltas
            .iter()
            .any(|delta| matches!(delta, Delta::Finished(..)));
        if finished {
            return finish_generation(deltas, || before_finish(session, token), publish);
        }
        publish(deltas)?;
        // The last emitted token needs no forward pass. A subsequent request
        // supplies its own authoritative transcript, including any generated tokens it keeps.
        if index + 1 < limit {
            token = session.step_greedy(token)?;
            if session.live.is_some() {
                session.refresh_live(false);
                let misses = session.last_misses();
                if let Some(live) = &mut session.live {
                    live.step(misses);
                }
            }
        }
    }
    finish_generation(
        parser.finish_budget()?,
        || before_finish(session, token),
        publish,
    )
}

fn finish_generation(
    deltas: Vec<Delta>,
    before_finish: impl FnOnce() -> io::Result<()>,
    publish: impl FnOnce(Vec<Delta>) -> io::Result<()>,
) -> io::Result<()> {
    before_finish()?;
    publish(deltas)
}

#[doc(hidden)]
pub fn greedy(logits: &[f32]) -> io::Result<u32> {
    let mut best = f32::NEG_INFINITY;
    let mut token = 0;
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "non-finite output logit",
            ));
        }
        if value > best {
            best = value;
            token = index as u32;
        }
    }
    Ok(token)
}

fn error(message: impl ToString, kind: &str) -> Value {
    json!({"error": {"message": message.to_string(), "type": kind}})
}

fn generation_error(cause: &io::Error) -> (u16, Value) {
    if cause.kind() == io::ErrorKind::OutOfMemory {
        (503, error("device memory unavailable", "server_error"))
    } else {
        (500, error("generation failed", "server_error"))
    }
}

fn generation_failure(request: Request, cause: &io::Error) -> io::Result<()> {
    let (status, body) = generation_error(cause);
    respond(request, status, body)
}

fn bad_request(request: Request, message: impl ToString) -> io::Result<()> {
    respond(request, 400, error(message, "invalid_request_error"))
}

fn respond(request: Request, status: u16, value: Value) -> io::Result<()> {
    request.respond(response_json(status, value))
}

fn response_json(status: u16, value: Value) -> Response<io::Cursor<Vec<u8>>> {
    let content_type =
        Header::from_bytes("Content-Type", "application/json").expect("valid HTTP header");
    Response::from_string(value.to_string())
        .with_status_code(status)
        .with_header(content_type)
}

fn write_checkpoint_completion(
    writer: &mut impl Write,
    version: HTTPVersion,
    body: Value,
) -> io::Result<()> {
    let body = body.to_string();
    let content_type =
        Header::from_bytes("Content-Type", "application/json").expect("valid HTTP header");
    // Render only the fixed-length header. The chunked encoder can hide its final
    // write error on drop, so transmit the complete body separately.
    Response::new(
        200.into(),
        vec![content_type],
        io::empty(),
        Some(body.len()),
        None,
    )
    .with_chunked_threshold(usize::MAX)
    .raw_print(&mut *writer, version, &[], true, None)?;
    writer.write_all(body.as_bytes())?;
    writer.flush()
}

struct Sse {
    writer: Box<dyn Write + Send>,
    last_write: Instant,
}

impl Sse {
    fn start(request: Request) -> io::Result<Self> {
        // Direct framing lets each SSE event flush immediately and reports a
        // client disconnect before advancing the sequence again.
        let mut writer = request.into_writer();
        writer.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
        writer.flush()?;
        Ok(Self {
            writer,
            last_write: Instant::now(),
        })
    }

    fn chunk(&mut self, bytes: &[u8]) -> io::Result<()> {
        write!(self.writer, "{:x}\r\n", bytes.len())?;
        self.writer.write_all(bytes)?;
        self.writer.write_all(b"\r\n")?;
        self.writer.flush()?;
        self.last_write = Instant::now();
        Ok(())
    }

    fn keepalive(&mut self) -> io::Result<()> {
        if self.last_write.elapsed() >= Duration::from_secs(1) {
            self.chunk(b": keep-alive\n\n")?;
        }
        Ok(())
    }

    fn finish(mut self) -> io::Result<()> {
        self.writer.write_all(b"0\r\n\r\n")?;
        self.writer.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_delta_is_not_sent_when_checkpoint_staging_fails() {
        let mut published = false;
        let finish = Delta::Finished(
            FinishReason::Stop,
            Usage {
                prompt_tokens: 3,
                completion_tokens: 1,
                total_tokens: 4,
            },
        );
        let error = finish_generation(
            vec![finish],
            || Err(io::Error::other("checkpoint staging failed")),
            |_| {
                published = true;
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(error.to_string(), "checkpoint staging failed");
        assert!(!published);
    }
    use crate::protocol::{FinishReason, Usage};

    #[derive(Default)]
    struct CompletionWriter {
        bytes: Vec<u8>,
        fail_tail: bool,
        fail_flush: bool,
    }

    impl Write for CompletionWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            const TAIL: &[u8] = b"CHECKPOINT_END";
            if self.fail_tail
                && let Some(offset) = bytes.windows(TAIL.len()).position(|window| window == TAIL)
            {
                if offset == 0 {
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                return self.bytes.write(&bytes[..offset]);
            }
            self.bytes.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.fail_flush {
                return Err(io::ErrorKind::ConnectionReset.into());
            }
            Ok(())
        }
    }

    #[test]
    fn plain_checkpoint_completion_propagates_final_body_and_flush_errors() {
        for text in [
            "CHECKPOINT_END".to_owned(),
            format!("{}CHECKPOINT_END", "é".repeat(16_500)),
        ] {
            let mut writer = CompletionWriter {
                fail_tail: true,
                ..CompletionWriter::default()
            };
            let outcome =
                write_checkpoint_completion(&mut writer, HTTPVersion(1, 1), json!({"text": &text}));
            let replay = Replay::default();
            assert_eq!(
                replay.check_delivery(outcome).unwrap_err().kind(),
                io::ErrorKind::BrokenPipe
            );
            assert!(replay.disconnected.get());
            let response = std::str::from_utf8(&writer.bytes).unwrap();
            assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(!response.contains("\r\nTransfer-Encoding:"));
            assert!(response.contains(&format!(
                "\r\nContent-Length: {}\r\n",
                json!({"text": text}).to_string().len()
            )));
        }

        let mut writer = CompletionWriter {
            fail_flush: true,
            ..CompletionWriter::default()
        };
        let body = json!({"text": "café CHECKPOINT_END"});
        let outcome = write_checkpoint_completion(&mut writer, HTTPVersion(1, 0), body.clone());
        assert_eq!(outcome.unwrap_err().kind(), io::ErrorKind::ConnectionReset);
        let content = body.to_string();
        let response = std::str::from_utf8(&writer.bytes).unwrap();
        let (headers, body) = response.split_once("\r\n\r\n").unwrap();
        assert!(headers.starts_with("HTTP/1.0 200 OK\r\n"));
        assert!(headers.contains(&format!("\r\nContent-Length: {}", content.len())));
        assert_eq!(body, content);
    }

    #[test]
    #[ignore = "requires the pinned model shards and exclusive RTX Ada GPU"]
    fn failed_plain_completion_keeps_the_published_anchor() -> io::Result<()> {
        let model = Model::open(
            std::env::var_os("QWENSTEIN_SHARD_1").expect("first pinned shard"),
            std::env::var_os("QWENSTEIN_SHARD_2").expect("second pinned shard"),
        )?;
        use std::sync::Arc;

        let model = Arc::new(model);
        // SAFETY: these immutable model mappings outlive the GPU session.
        let weights = unsafe { model.map_weights()? };
        let mut session = Session::load_server(
            model.clone(),
            &weights,
            4096,
            false,
            Some(Path::new("profiles/default.qprof")),
            false,
        )?;
        let mut turns = TurnSlot::default();
        let key = Some("plain-response");
        let base = [8556, 2542, 66034];
        let branch = [8556, 2542, 66034, 19490];

        let replay = server::begin(&mut turns, &mut session, key, &base, [0, 0])?;
        assert_eq!(replay.cached_tokens, 0);
        for token in &base[..2] {
            session.ingest(*token)?;
        }
        write_checkpoint_completion(&mut Vec::new(), HTTPVersion(1, 1), json!({"text": "base"}))?;
        server::finish(&mut turns, &mut session, replay, true)?;

        for (fail_tail, fail_flush) in [(true, false), (false, true)] {
            let replay = server::begin(&mut turns, &mut session, key, &branch, [0, 0])?;
            assert_eq!(replay.cached_tokens, 2);
            session.ingest(branch[2])?;
            session.ingest(branch[3])?;
            let mut writer = CompletionWriter {
                fail_tail,
                fail_flush,
                ..CompletionWriter::default()
            };
            let outcome = write_checkpoint_completion(
                &mut writer,
                HTTPVersion(1, 1),
                json!({"text": "CHECKPOINT_END"}),
            );
            assert_eq!(
                outcome.as_ref().unwrap_err().kind(),
                if fail_tail {
                    io::ErrorKind::BrokenPipe
                } else {
                    io::ErrorKind::ConnectionReset
                },
            );
            server::finish(&mut turns, &mut session, replay, outcome.is_ok())?;
        }

        let replay = server::begin(&mut turns, &mut session, key, &branch, [0, 0])?;
        assert_eq!(replay.cached_tokens, 2);
        session.ingest(branch[2])?;
        let outcome = write_checkpoint_completion(
            &mut Vec::new(),
            HTTPVersion(1, 1),
            json!({"text": "branch"}),
        );
        server::finish(&mut turns, &mut session, replay, outcome.is_ok())?;
        outcome?;
        let cached = server::begin(&mut turns, &mut session, key, &branch, [0, 0])?.cached_tokens;
        assert_eq!(cached, 3);
        println!(
            "qwenstein test evidence {}",
            json!({"faults": 2, "cached": cached})
        );
        Ok(())
    }

    #[test]
    fn turn_checkpoint_header_requires_one_nonempty_session_value() {
        let header = |name: &str, value: &str| Header::from_bytes(name, value).unwrap();
        assert_eq!(session_key(&[]).unwrap(), None);
        assert_eq!(session_key(&[header("Other", "alpha")]).unwrap(), None);
        assert_eq!(
            session_key(&[header("X-Qwenstein-Session", "")]).unwrap(),
            None
        );
        assert_eq!(
            session_key(&[header("x-qwenstein-session", "alpha")]).unwrap(),
            Some("alpha")
        );
        assert!(
            session_key(&[
                header("x-qwenstein-session", "alpha"),
                header("X-Qwenstein-Session", "beta"),
            ])
            .is_err()
        );
    }

    #[test]
    fn sse_short_writes_in_tool_arguments_and_before_done() {
        use crate::protocol::ToolCall;
        use std::sync::{Arc, Mutex};

        struct Limited {
            bytes: Arc<Mutex<Vec<u8>>>,
            limit: usize,
        }

        impl Write for Limited {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                let mut bytes = self.bytes.lock().unwrap();
                if bytes.len() == self.limit {
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                let n = buf.len().min(3).min(self.limit - bytes.len());
                bytes.extend_from_slice(&buf[..n]);
                Ok(n)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let meta = CompletionMeta {
            request_id: "short",
            model: MODEL_ID,
            created: 0,
        };
        let mut payload = Vec::new();
        for delta in [
            Delta::ToolCall(ToolCall {
                index: 0,
                id: "call_local".into(),
                name: "lookup".into(),
                arguments: json!({"city":"São Paulo"}),
            }),
            Delta::Finished(
                FinishReason::ToolCalls,
                Usage {
                    prompt_tokens: 17,
                    completion_tokens: 8,
                    total_tokens: 25,
                },
            ),
        ] {
            meta.write_delta_with_cached_tokens(&mut payload, &delta, true, 12)
                .unwrap();
        }
        let frame = format!(
            "{:x}\r\n{}\r\n",
            payload.len(),
            std::str::from_utf8(&payload).unwrap()
        );
        assert_eq!(frame.matches("data: [DONE]\n\n").count(), 1);
        let send = |limit| {
            let bytes = Arc::new(Mutex::new(Vec::new()));
            let mut stream = Sse {
                writer: Box::new(Limited {
                    bytes: bytes.clone(),
                    limit,
                }),
                last_write: Instant::now(),
            };
            let result = stream.chunk(&payload);
            drop(stream);
            (
                result,
                Arc::try_unwrap(bytes).unwrap().into_inner().unwrap(),
            )
        };
        for limit in [
            frame.find("São Paulo").unwrap() + 2,
            frame.find("data: [DONE]").unwrap(),
        ] {
            let (result, bytes) = send(limit);
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
            assert_eq!(bytes, &frame.as_bytes()[..limit]);
        }
        let (result, bytes) = send(usize::MAX);
        result.unwrap();
        assert_eq!(bytes, frame.as_bytes());

        let replay = Replay::default();
        replay.stream_closed();
        assert!(!replay.disconnected.get());
        replay
            .timing
            .first_event
            .set(Some(Duration::from_millis(1)));
        replay.stream_closed();
        assert!(replay.disconnected.get());

        let restored = Replay {
            retry: Some((257, 17)),
            ..Replay::default()
        };
        restored.stream_closed();
        assert!(restored.disconnected.get());

        let replay = Replay::default();
        let stream = Sse {
            writer: Box::new(CompletionWriter {
                fail_flush: true,
                ..CompletionWriter::default()
            }),
            last_write: Instant::now(),
        };
        let err = replay.check_delivery(stream.finish()).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ConnectionReset);
        assert!(replay.disconnected.get());
        let other = Replay::default();
        assert!(
            other
                .check_delivery(Err(io::ErrorKind::OutOfMemory.into()))
                .is_err()
        );
        assert!(!other.disconnected.get());
    }

    #[test]
    fn cached_prompt_usage_matches_in_plain_and_sse() -> io::Result<()> {
        let meta = CompletionMeta {
            request_id: "cached-use",
            model: MODEL_ID,
            created: 0,
        };
        let counts = Usage {
            prompt_tokens: 13,
            completion_tokens: 2,
            total_tokens: 15,
        };
        let finish = Delta::Finished(FinishReason::Stop, counts);
        let response = ParsedResponse::from_deltas(vec![Delta::Assistant, finish.clone()])?;
        assert_eq!(
            meta.response(&response)["usage"]["prompt_tokens_details"]["cached_tokens"],
            0
        );
        let plain = meta.response_with_cached_tokens(&response, 12);
        assert_eq!(plain["usage"]["prompt_tokens_details"]["cached_tokens"], 12);
        assert_eq!(plain["usage"]["total_tokens"], 15);
        let mut output = Vec::new();
        meta.write_delta_with_cached_tokens(&mut output, &finish, true, 12)?;
        let output = std::str::from_utf8(&output).unwrap();
        let entries: Vec<Value> = output
            .lines()
            .filter_map(|line| {
                line.strip_prefix("data: ")
                    .filter(|value| *value != "[DONE]")
            })
            .map(|value| serde_json::from_str(value).unwrap())
            .collect();
        assert_eq!(entries.len(), 2);
        assert!(entries[0]["usage"].is_null());
        assert_eq!(entries[1]["usage"], plain["usage"]);
        Ok(())
    }
}
