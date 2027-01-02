use super::*;
use crate::protocol::BareBooleanMode;
use crate::runtime::{AutoVram, Session};
use std::{ffi::OsStr, sync::Arc};

const HEADERLESS_CACHE_QUALIFIED: bool = true;
const RAM_CACHE_QUALIFIED: bool = true;
const DISK_CACHE_QUALIFIED: bool = true;
const IDLE_SAVE_QUALIFIED: bool = false;

#[cfg(windows)]
static STOP_SERVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
unsafe extern "system" fn shutdown_handler(event: u32) -> i32 {
    if matches!(event, 0 | 1) {
        STOP_SERVER.store(true, std::sync::atomic::Ordering::Relaxed);
        1
    } else {
        0
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetConsoleCtrlHandler(handler: unsafe extern "system" fn(u32) -> i32, add: i32) -> i32;
}

struct ServerShutdown;

#[cfg(windows)]
impl Drop for ServerShutdown {
    fn drop(&mut self) {
        unsafe { SetConsoleCtrlHandler(shutdown_handler, 0) };
    }
}

#[cfg(windows)]
fn install_shutdown() -> io::Result<ServerShutdown> {
    STOP_SERVER.store(false, std::sync::atomic::Ordering::Relaxed);
    if unsafe { SetConsoleCtrlHandler(shutdown_handler, 1) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(ServerShutdown)
}

#[cfg(windows)]
fn stopping() -> bool {
    STOP_SERVER.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(windows))]
fn install_shutdown() -> io::Result<ServerShutdown> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Windows disk cache required",
    ))
}

#[cfg(not(windows))]
fn stopping() -> bool {
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServeMode {
    Auto,
    Static,
    Fitted,
}

impl ServeMode {
    fn select(
        self,
        capacity: u32,
        bundled: impl FnOnce() -> io::Result<bool>,
    ) -> io::Result<(Self, &'static str)> {
        if self != Self::Auto {
            return Ok((self, "explicit"));
        }
        if !Session::exact_fitted_capacity(capacity) {
            return Ok((Self::Static, "unqualified-capacity"));
        }
        if !bundled()? {
            return Ok((Self::Static, "custom-profile"));
        }
        let reason = if capacity == Session::LONG_CONTEXT {
            "experimental-512k"
        } else {
            "qualified-capacity"
        };
        Ok((Self::Fitted, reason))
    }

    fn allows_fitted_fallback(self, error: &io::Error) -> bool {
        self == Self::Auto
            && error.kind() == io::ErrorKind::OutOfMemory
            && !Session::fixed_geometry_rejected(error)
    }
}

fn check_server_setting(name: &OsStr) -> io::Result<()> {
    let name = name.to_string_lossy().to_ascii_uppercase();
    let Some(suffix) = name.strip_prefix("QWENSTEIN_ENGINE_") else {
        return Ok(());
    };
    match suffix {
        "LIB_DIR" | "BARE_BOOLEAN" | "GEOMETRY" | "AUTO_VRAM" | "TELEMETRY_PORT"
        | "PREFILL_RETRY" | "CACHE_RAM" | "CACHE_DISK" | "CACHE_DIR" | "CACHE_IDLE_SAVE"
        | "AGENT_API" | "REPLAY_IDS" | "PREFILL_CPU_TIME" | "PREFILL_TRACE" => Ok(()),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported server setting {name}, remove it"),
        )),
    }
}

fn auto_vram(value: Option<&OsStr>) -> io::Result<AutoVram> {
    match value {
        None => Ok(AutoVram::Default),
        Some(v) if v == "0" => Ok(AutoVram::Disabled),
        Some(v) if v == "1" => Ok(AutoVram::Enabled),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "QWENSTEIN_ENGINE_AUTO_VRAM must be 0 or 1",
        )),
    }
}

fn cache_size(value: &str) -> io::Result<usize> {
    let (number, unit) = if let Some(n) = value.strip_suffix(['G', 'g']) {
        (n, 1 << 30)
    } else if let Some(n) = value.strip_suffix(['M', 'm']) {
        (n, 1 << 20)
    } else {
        (value, 1)
    };
    number
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(unit))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid cache size"))
}

fn cache_setting(name: &str) -> io::Result<Option<usize>> {
    match std::env::var(name) {
        Ok(value) => cache_size(&value).map(Some),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(io::Error::new(io::ErrorKind::InvalidInput, error)),
    }
}

fn idle_interval() -> io::Result<Duration> {
    let seconds = match std::env::var("QWENSTEIN_ENGINE_CACHE_IDLE_SAVE") {
        Ok(value) => value
            .parse::<u64>()
            .map_err(|_| io::Error::other("QWENSTEIN_ENGINE_CACHE_IDLE_SAVE must be seconds"))?,
        Err(std::env::VarError::NotPresent) => {
            if IDLE_SAVE_QUALIFIED {
                30
            } else {
                0
            }
        }
        Err(error) => return Err(io::Error::new(io::ErrorKind::InvalidInput, error)),
    };
    Ok(Duration::from_secs(seconds))
}

fn bare_boolean_mode(value: Result<&str, &std::env::VarError>) -> io::Result<BareBooleanMode> {
    match value {
        Err(std::env::VarError::NotPresent) | Ok("1") => Ok(BareBooleanMode::Compatible),
        Ok("0") => Ok(BareBooleanMode::Strict),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "QWENSTEIN_ENGINE_BARE_BOOLEAN must be 0 or 1",
        )),
    }
}

#[cfg(test)]
#[test]
fn response_compatibility_policy() {
    assert_eq!(auto_vram(None).unwrap(), AutoVram::Default);
    assert_eq!(
        auto_vram(Some(OsStr::new("0"))).unwrap(),
        AutoVram::Disabled
    );
    assert_eq!(auto_vram(Some(OsStr::new("1"))).unwrap(), AutoVram::Enabled);
    for invalid in ["", "yes", "true", "2", " 1"] {
        assert!(auto_vram(Some(OsStr::new(invalid))).is_err());
    }
    assert_eq!(
        bare_boolean_mode(Err(&std::env::VarError::NotPresent)).unwrap(),
        BareBooleanMode::Compatible
    );
    assert_eq!(bare_boolean_mode(Ok("0")).unwrap(), BareBooleanMode::Strict);
    assert!(bare_boolean_mode(Ok("shadow")).is_err());
    for setting in [
        "QWENSTEIN_ENGINE_BARE_BOOLEAN",
        "QWENSTEIN_ENGINE_GEOMETRY",
        "QWENSTEIN_ENGINE_AUTO_VRAM",
        "QWENSTEIN_ENGINE_PREFILL_RETRY",
        "QWENSTEIN_ENGINE_PREFILL_TRACE",
    ] {
        check_server_setting(OsStr::new(setting)).unwrap();
    }
}

#[cfg(test)]
#[test]
fn gate_build_linker_path_does_not_override_runtime_policy() {
    // The documented Windows build leaves this linker setting in the shell.
    for name in [
        "QWENSTEIN_ENGINE_LIB_DIR",
        "qwenstein_engine_lib_dir",
        "QWEN_ON_DEMAND",
        "PATH",
    ] {
        check_server_setting(OsStr::new(name)).unwrap();
    }
    for name in [
        "qwenstein_engine_profile_file",
        "QWENSTEIN_ENGINE_EXPERIMENT",
    ] {
        let error = check_server_setting(OsStr::new(name)).unwrap_err();
        assert!(error.to_string().contains("remove it"));
    }
}

#[cfg(test)]
#[test]
fn gate_defaults_are_capacity_scoped_and_explicit_modes_win() {
    use ServeMode::*;

    for capacity in [4095, 262_145, 524_287, 524_289, 1_048_576] {
        assert_eq!(
            Auto.select(capacity, || unreachable!()).unwrap(),
            (Static, "unqualified-capacity"),
            "capacity {capacity}"
        );
    }
    for capacity in [
        4096, 4097, 32_768, 65_536, 98_304, 100_000, 131_072, 196_608, 262_144, 524_288,
    ] {
        let reason = if capacity == 524_288 {
            "experimental-512k"
        } else {
            "qualified-capacity"
        };
        assert_eq!(
            Auto.select(capacity, || Ok(true)).unwrap(),
            (Fitted, reason)
        );
        assert_eq!(
            Auto.select(capacity, || Ok(false)).unwrap(),
            (Static, "custom-profile")
        );
        assert_eq!(
            Static.select(capacity, || unreachable!()).unwrap(),
            (Static, "explicit")
        );
    }
    for capacity in [131_072, 524_288] {
        assert_eq!(
            Fitted.select(capacity, || unreachable!()).unwrap(),
            (Fitted, "explicit")
        );
    }
}

#[cfg(test)]
#[test]
fn gate_only_automatic_resource_errors_can_fall_back() {
    let oom = io::Error::from(io::ErrorKind::OutOfMemory);
    let invalid = io::Error::from(io::ErrorKind::InvalidData);
    assert!(ServeMode::Auto.allows_fitted_fallback(&oom));
    assert!(!ServeMode::Auto.allows_fitted_fallback(&invalid));
    assert!(!ServeMode::Fitted.allows_fitted_fallback(&oom));
    let fixed = Session::simulate_fixed_geometry_rejection();
    assert_eq!(fixed.kind(), io::ErrorKind::OutOfMemory);
    assert!(!ServeMode::Auto.allows_fitted_fallback(&fixed));
}

pub fn serve_with_mode(
    shard_a: &Path,
    shard_b: &Path,
    port: u16,
    context: usize,
    requested: ServeMode,
) -> io::Result<()> {
    for (name, _) in std::env::vars_os() {
        check_server_setting(&name)?;
    }
    let bare_boolean =
        bare_boolean_mode(std::env::var("QWENSTEIN_ENGINE_BARE_BOOLEAN").as_deref())?;
    let expand = auto_vram(std::env::var_os("QWENSTEIN_ENGINE_AUTO_VRAM").as_deref())?;
    let idle_interval = idle_interval()?;
    let capacity = u32::try_from(context)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid context"))?;
    let (mut mode, mut reason) = requested.select(capacity, Session::fitted_profile_matches)?;
    let explicit_ram = cache_setting("QWENSTEIN_ENGINE_CACHE_RAM")?;
    // A machine too small for the multi-session default keeps the
    // active-session and shared-prefix cache instead of losing both.
    let default_ram = if explicit_ram.is_none() && RAM_CACHE_QUALIFIED {
        let model_bytes = std::fs::metadata(shard_a)?
            .len()
            .saturating_add(std::fs::metadata(shard_b)?.len()) as usize;
        Session::default_prompt_cache_ram(model_bytes)
    } else {
        0
    };
    let full_cache = explicit_ram.is_some() || default_ram > 0;
    let cache_ram = if let Some(bytes) = explicit_ram {
        bytes
    } else if default_ram > 0 {
        default_ram
    } else if HEADERLESS_CACHE_QUALIFIED {
        512 * (1 << 20)
    } else {
        0
    };
    let text_memo_bytes = if cache_ram >= 128 * (1 << 20) {
        4 * (1 << 20)
    } else {
        0
    };
    let explicit_disk = cache_setting("QWENSTEIN_ENGINE_CACHE_DISK")?;
    let disk_on = explicit_disk.map_or(DISK_CACHE_QUALIFIED, |bytes| bytes > 0);
    let cache_dir = std::env::var_os("QWENSTEIN_ENGINE_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|root| {
                std::path::PathBuf::from(root)
                    .join("Qwenstein")
                    .join("prompt-cache")
            })
        });
    let early_preload = match cache_dir.as_deref() {
        Some(dir) if disk_on && full_cache && !idle_interval.is_zero() => {
            // Read the records while CUDA and the model start. Archive admission
            // still checks the actual loaded geometry before any entry is used.
            Session::prepare_prompt_cache_preload(dir, context, cache_ram - text_memo_bytes)
                .unwrap_or_else(|error| {
                    eprintln!("qwenstein could not start cache preload: {error}");
                    None
                })
        }
        _ => None,
    };
    let mut model = Model::open(shard_a, shard_b)?;
    let tokenizer = Tokenizer::from_model(&mut model)?;
    let model = Arc::new(model);
    // Model owns the file guards for this session and the CPU worker pool.
    let weights = unsafe { model.map_weights()? };
    let load_static =
        || Session::load_server(Arc::clone(&model), &weights, capacity, false, None, false);
    let mut session = match mode {
        ServeMode::Fitted => {
            match Session::load_fitted_server_policy(Arc::clone(&model), &weights, capacity, expand)
            {
                Ok(session) => session,
                Err(error) if requested.allows_fitted_fallback(&error) => {
                    // The failed loader has already released its fenced trial session.
                    eprintln!("qwenstein fitted admission fallback: {error}");
                    mode = ServeMode::Static;
                    reason = "fitted-out-of-memory";
                    load_static()?
                }
                Err(error) => return Err(error),
            }
        }
        _ => load_static()?,
    };
    let fitted = mode == ServeMode::Fitted;
    if cache_ram > 0 {
        session.configure_prompt_cache(cache_ram - text_memo_bytes, full_cache)?;
    }
    let budget = session.budget()?;
    let geometry = session.geometry_receipt();
    let prefill_chunk = session.prefill_chunk_size();
    let cache_disk = if disk_on {
        let disk = (|| {
            let dir = cache_dir
                .as_deref()
                .ok_or_else(|| io::Error::other("LOCALAPPDATA is unavailable for the cache"))?;
            let profile = Path::new("profiles/default.qprof");
            let mut policy = json!({
                "capacity": capacity, "kv": "Q8_0", "mode": format!("{mode:?}"),
                "boolean": format!("{bare_boolean:?}"), "prefill_retry": session.prefill_retry_enabled(),
                "memory_profile": geometry["profile"], "prefill_chunk": prefill_chunk,
                "geometry": geometry["level"], "selected_bytes": geometry["selected_free_bytes"],
                "slots": budget.slots_per_pool, "arena_bytes": budget.arena_bytes,
            });
            if let Some(plan) = geometry.get("plan_id") {
                // The final reference map, not transient free bytes or retry
                // reasons, determines which snapshots can be replayed.
                policy["geometry"] = plan.clone();
                policy["placement_sha256"] = geometry["placement_sha256"].clone();
                policy["reserve_slots"] = json!(session.fitted_reserve());
            }
            session.configure_disk_prompt_cache(
                dir,
                explicit_disk,
                &policy,
                weights.weight_hashes(),
                profile,
            )
        })();
        match disk {
            Ok(bytes) => bytes,
            Err(error) => {
                eprintln!("qwenstein could not open disk cache: {error}");
                0
            }
        }
    } else {
        0
    };
    let _shutdown = (cache_disk > 0).then(install_shutdown).transpose()?;
    let idle_save = cache_disk > 0 && !idle_interval.is_zero();
    if idle_save {
        session.attach_prompt_cache_preload(early_preload)?;
    } else {
        drop(early_preload);
    }
    let prompt_cache = cache_ram > 0 || cache_disk > 0;
    let source = match (requested, mode) {
        (ServeMode::Auto, _) => "automatic",
        (_, ServeMode::Fitted) => "experimental-exact-fitted-a2",
        _ => "explicit-adapt",
    };
    eprintln!(
        "qwenstein server policy {}",
        json!({
            "source": source, "reason": reason,
            "adapt": fitted,
            "fitted": fitted, "hc0": false, "capacity": capacity,
            "strict_k2": bare_boolean == BareBooleanMode::Strict,
            "prefill_retry": session.prefill_retry_enabled(),
            "bare_boolean": match bare_boolean {
                BareBooleanMode::Strict => "0", BareBooleanMode::Compatible => "1", BareBooleanMode::Shadow => "shadow",
            },
            "profile": "profiles/default.qprof",
            "slots_per_pool": budget.slots_per_pool,
            "geometry": geometry, "prefill_chunk": prefill_chunk,
            "reserve_slots": session.fitted_reserve(),
            "expert_budget_bytes": budget.expert_budget_bytes,
            "expert_pool_bytes": budget.expert_bytes,
            "arena_bytes": budget.arena_bytes,
            "vram_free_bytes": budget.vram_free_bytes,
            "cache_ram_bytes": cache_ram,
            "cache_text_bytes": text_memo_bytes,
            "cache_ram_active": session.ram_cache_active(),
            "cache_disk_bytes": cache_disk,
            "cache_idle_s": if idle_save { idle_interval.as_secs() } else { 0 },
        })
    );
    let mut turns = TurnSlot {
        bare_boolean,
        boolean_prefix_checkpoint: bare_boolean == BareBooleanMode::Compatible,
        prompt_cache,
        agent_api: std::env::var("QWENSTEIN_ENGINE_AGENT_API").as_deref() == Ok("1"),
        replay_digest: std::env::var("QWENSTEIN_ENGINE_REPLAY_IDS").as_deref() == Ok("1"),
        text_memo: (text_memo_bytes > 0).then(|| (text_memo_bytes, String::new(), Vec::new())),
        ..TurnSlot::default()
    };
    let server = Server::http((std::net::Ipv4Addr::LOCALHOST, port)).map_err(io::Error::other)?;
    eprintln!("qwenstein bare_boolean mode={bare_boolean:?}");
    eprintln!(
        "qwenstein check readiness for diagnostic chat at http://{}/v1/models",
        server.server_addr()
    );
    if let Some(value) = std::env::var_os("QWENSTEIN_ENGINE_TELEMETRY_PORT") {
        let port = value
            .to_str()
            .and_then(|s| s.parse::<u16>().ok())
            .filter(|&p| p != 0)
            .ok_or_else(|| io::Error::other("invalid telemetry port"))?;
        let gguf = std::fs::metadata(shard_a)?.len() + std::fs::metadata(shard_b)?.len();
        session.live = Some(Box::new(crate::runtime::telemetry::Live::start(
            port, capacity, &budget, cache_disk, gguf, &session, shard_a,
        )?));
    }
    let mut index = 0_u64;
    let mut dirty = false;
    let mut idle_attempted = false;
    let mut last_request = Instant::now();
    let mut pending = None;
    loop {
        let request = if cache_disk > 0 {
            if stopping() {
                break;
            }
            let next = match pending.take() {
                Some(request) => Some(request),
                None => server.recv_timeout(Duration::from_millis(250))?,
            };
            let Some(request) = next else {
                if idle_save {
                    if session.service_prompt_cache(false) {
                        dirty = false;
                    }
                    if dirty && !idle_attempted && last_request.elapsed() >= idle_interval {
                        idle_attempted = true;
                        let mut receive_error = None;
                        let result = session.start_idle_prompt_save(|| {
                            match server.try_recv() {
                                Ok(request) => pending = request,
                                Err(error) => receive_error = Some(error),
                            }
                            pending.is_some() || receive_error.is_some() || stopping()
                        });
                        if let Some(error) = receive_error {
                            return Err(error);
                        }
                        if let Err(error) = result {
                            eprintln!("qwenstein could not capture idle prompt: {error}");
                        }
                    }
                }
                continue;
            };
            request
        } else {
            let Ok(request) = server.recv() else {
                break;
            };
            request
        };
        if idle_save {
            session.service_prompt_cache(true);
        }
        let prior = turns.committed_turns;
        let request_id = format!("chatcmpl-{}-{index}", std::process::id());
        index += 1;
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_secs();
        let meta = CompletionMeta {
            request_id: &request_id,
            model: MODEL_ID,
            created,
        };
        let handled = handle(
            request,
            &tokenizer,
            &mut session,
            context,
            &meta,
            &mut turns,
        );
        session.refresh_live(true);
        if let Some(live) = &mut session.live {
            live.finish(handled.is_ok());
        }
        if let Err(error) = handled {
            eprintln!("qwenstein {request_id}: {error}");
        }
        if idle_save {
            dirty |= prior != turns.committed_turns;
            idle_attempted = false;
            last_request = Instant::now();
        }
        if fitted {
            match session.fitted_activity() {
                Ok((swaps, mapped)) => {
                    eprintln!("qwenstein {request_id}: fitted swaps={swaps} mapped_ranks={mapped}");
                }
                Err(error) => eprintln!("qwenstein {request_id}: {error}"),
            }
        }
    }
    if cache_disk > 0 {
        session.stop_prompt_cache_background();
        session.flush_prompt_cache()?;
    }
    Ok(())
}

fn can_reuse_active(
    enabled: bool,
    owner: Option<&str>,
    key: Option<&str>,
    exact_prefix: bool,
) -> bool {
    exact_prefix && (enabled || (key.is_some() && key == owner))
}

#[test]
fn active_prefix_without_header() {
    assert!(can_reuse_active(true, None, None, true));
    assert!(can_reuse_active(true, Some("previous"), None, true));
    assert!(!can_reuse_active(true, None, None, false));
    assert!(!can_reuse_active(true, Some("a"), Some("a"), false));
    assert!(!can_reuse_active(false, None, None, true));
    assert!(can_reuse_active(false, Some("a"), Some("a"), true));
}

pub(super) fn begin(
    turns: &mut TurnSlot,
    session: &mut Session<'_>,
    key: Option<&str>,
    prompt: &[u32],
    boundaries: [usize; 2],
) -> io::Result<Replay> {
    session.prioritize_prompt_cache_request();
    let prefix_cuts = session.chat_prefix_cuts(boundaries);
    let base = session.position();
    if let Some(first) = session.restore_cancelled_prompt(prompt, prefix_cuts, key)? {
        return Ok(Replay {
            retry: Some((base, first)),
            cached_tokens: prompt.len(),
            advance: true,
            new_owner: key.map(str::to_owned),
            prefix_cuts,
            commit_chat_end: true,
            cache_source: "ram-active",
            ..Replay::default()
        });
    }
    if let Some((cached_tokens, canonical, source)) =
        session.restore_ram_prompt(prompt, prefix_cuts, key)?
    {
        return Ok(Replay {
            cached_tokens,
            advance: true,
            new_owner: key.map(str::to_owned),
            prefix_cuts,
            shared_prefix: canonical,
            commit_chat_end: true,
            cache_source: source,
            ..Replay::default()
        });
    }
    if can_reuse_active(turns.prompt_cache, turns.owner.as_deref(), key, true)
        && let Some(cached_tokens) = session.restore_prompt_checkpoint(prompt)?
    {
        return Ok(Replay {
            cached_tokens,
            advance: true,
            commit_chat_end: turns.prompt_cache,
            new_owner: if turns.prompt_cache {
                key.map(str::to_owned)
            } else {
                None
            },
            ..Replay::default()
        });
    }
    if let Some(cached_tokens) = session.restore_shared_prefix(prompt, prefix_cuts)? {
        return Ok(Replay {
            cached_tokens,
            advance: true,
            new_owner: key.map(str::to_owned),
            prefix_cuts,
            shared_prefix: true,
            commit_chat_end: true,
            ..Replay::default()
        });
    }
    session.park_ram_prompt()?;
    session.reset()?;
    turns.owner = None;
    Ok(Replay {
        capture_boolean_prefix: !session.ram_checkpoints_active()
            && turns.boolean_prefix_checkpoint
            && (turns.prompt_cache || key.is_some()),
        new_owner: key.map(str::to_owned),
        advance: turns.prompt_cache,
        commit_chat_end: turns.prompt_cache,
        prefix_cuts,
        ..Replay::default()
    })
}

pub(super) fn finish(
    turns: &mut TurnSlot,
    session: &mut Session<'_>,
    replay: Replay,
    complete: bool,
) -> io::Result<()> {
    if complete && replay.captures_checkpoint() {
        if session.ram_checkpoints_active()
            || !replay.boolean_converted
            || session.saved_boolean_prefix().is_none()
        {
            if let Err(error) = session.save_checkpoint() {
                if let Some((base, _)) = replay.retry {
                    session.rollback_chat(base, None, replay.prefix_cuts, None)?;
                }
                return Err(error);
            }
        }
        if session.ram_cache_active() {
            session.publish_ram_answer(replay.new_owner.as_deref())?;
            eprintln!(
                "qwenstein prompt cache RAM bytes={}",
                session.ram_cache_bytes()
            );
        }
        if turns.prompt_cache {
            turns.owner = replay.new_owner;
        } else if let Some(owner) = replay.new_owner {
            turns.owner = Some(owner);
        }
        turns.committed_turns = turns.committed_turns.wrapping_add(1);
    } else if !complete && session.ram_cache_active() {
        if (replay.disconnected.get() && session.ram_checkpoints_active()) || replay.retry.is_some()
        {
            let base = replay.retry.map_or(replay.cached_tokens, |(base, _)| base);
            let interrupted = replay
                .disconnected
                .get()
                .then(|| replay.prediction.get())
                .flatten();
            session.rollback_chat(base, interrupted, replay.prefix_cuts, replay.new_owner)?;
            if turns.replay_digest {
                eprintln!(
                    "qwenstein rollback position={} cache_bytes={}",
                    session.position(),
                    session.ram_cache_bytes()
                );
            }
        } else {
            session.discard_ram_suffix()?;
        }
    }
    Ok(())
}

pub(super) fn generate(
    session: &mut Session<'_>,
    prompt: &[u32],
    limit: usize,
    parser: ResponseParser<'_>,
    replay: &Replay,
    publish: impl FnMut(Vec<Delta>) -> io::Result<()>,
) -> io::Result<()> {
    let base = session.position();
    let cached_tokens = replay.cached_tokens;
    let mut decode_started = None;
    let result = session.with_active_workers(|session| {
        generate_tokens(
            session,
            limit,
            parser,
            publish,
            |session, publish| {
                let suffix = prompt
                    .get(session.position()..)
                    .ok_or_else(|| io::Error::other("checkpoint exceeds prompt prefill"))?;
                let base = session.position();
                let reused = !replay.shared_prefix
                    && cached_tokens > 0
                    && cached_tokens == base
                    && session.saved_boolean_prefix() != Some(base);
                session.refresh_live(true);
                if let Some(live) = &mut session.live {
                    live.begin(base, suffix.len());
                }
                let prefill_started = Instant::now();
                let first = if let Some((_, first)) = replay.retry {
                    debug_assert!(suffix.is_empty());
                    first
                } else {
                    let first = session.prefill_http_prompt(
                        suffix,
                        reused,
                        replay.capture_boolean_prefix,
                        replay.prefix_cuts,
                        || publish(Vec::new()),
                    )?;
                    replay.timing.prefill.set(prefill_started.elapsed());
                    first
                };
                replay.prediction.set(Some((prompt.len(), first)));
                if let Some(started) = replay.timing.started {
                    let elapsed = started.elapsed();
                    replay.timing.first_token.set(Some(elapsed));
                    session.refresh_live(true);
                    if let Some(live) = &mut session.live {
                        live.first(elapsed, replay.timing.prefill.get());
                    }
                }
                decode_started = Some(Instant::now());
                Ok(first)
            },
            |session, token| {
                if replay.commit_chat_end && Tokenizer::is_chat_end(token) {
                    session.ingest(token)?;
                }
                Ok(())
            },
        )
    });
    if let Some(decode_started) = decode_started {
        replay.timing.decode.set(decode_started.elapsed());
        replay
            .timing
            .decode_steps
            .set(session.position().saturating_sub(prompt.len()));
    }
    if result
        .as_ref()
        .is_err_and(|cause| cause.kind() == io::ErrorKind::OutOfMemory)
    {
        if base == 0 {
            session.reset()?;
        } else {
            session.restore_checkpoint()?;
        }
    }
    result
}

#[cfg(test)]
#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn allocation_failure_returns_http_503_and_retries() {
    http_recovery(false);
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned GGUF, fitted A2 at 128K and exclusive RTX Ada GPU"]
fn http_prefill_retry_returns_clean_reply() {
    http_recovery(true);
}

#[cfg(test)]
fn http_recovery(prefill_retry: bool) {
    use crate::runtime::TestCudaAllocation;
    use std::{net::TcpStream, thread};

    let shard = |name| {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .unwrap()
    };
    let mut model = Model::open(&shard("QWEN_SHARD1"), &shard("QWEN_SHARD2")).unwrap();
    let tokenizer = Tokenizer::from_model(&mut model).unwrap();
    let model = Arc::new(model);
    let weights = unsafe { model.map_weights().unwrap() };
    let profile = Path::new("profiles/default.qprof");
    let capacity = if prefill_retry { 131072 } else { 4096 };
    let mut session = if prefill_retry {
        Session::load_exact_fitted_server(model.clone(), &weights, capacity)
    } else {
        Session::load_server(
            model.clone(),
            &weights,
            capacity,
            false,
            Some(profile),
            false,
        )
    }
    .unwrap();
    let server = Server::http((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let address = server.server_addr().to_ip().unwrap();
    let meta = CompletionMeta {
        request_id: "k1",
        model: MODEL_ID,
        created: 0,
    };
    let mut turns = TurnSlot::default();
    let mut request = |session: &mut Session<'_>, stream| {
        let repetitions = if prefill_retry { 1350 } else { 22 };
        let content = "This is background information. ".repeat(repetitions)
            + "Reply with just the word hello.";
        let body = json!({
            "model": MODEL_ID, "messages": [{"role": "user", "content": content}],
            "max_tokens": 12, "temperature": 0, "stream": stream
        })
        .to_string();
        thread::scope(|scope| {
            let client = scope.spawn(move || {
                let mut socket = TcpStream::connect(address).unwrap();
                socket.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
                write!(
                    socket,
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                let mut response = String::new();
                socket.read_to_string(&mut response).unwrap();
                response
            });
            handle(
                server
                    .recv_timeout(Duration::from_secs(15))
                    .unwrap()
                    .unwrap(),
                &tokenizer,
                session,
                capacity as usize,
                &meta,
                &mut turns,
            )
            .unwrap();
            client.join().unwrap()
        })
    };
    if prefill_retry {
        let control = request(&mut session, false);
        session.simulate_prefill_cpu_stall();
        let tested = request(&mut session, false);
        assert!(control.starts_with("HTTP/1.1 200 "), "{control}");
        assert!(tested.starts_with("HTTP/1.1 200 "), "{tested}");
        assert_eq!(
            tested.split_once("\r\n\r\n").unwrap().1,
            control.split_once("\r\n\r\n").unwrap().1
        );
        eprintln!("HTTP prefill retry capacity={capacity} status=200 same_reply=true");
        return;
    }
    // The client and server use the same session for the successful retry.
    let mut recovered = 0;
    for stream in [false, true] {
        let control = request(&mut session, stream);
        assert!(control.starts_with("HTTP/1.1 200 "), "{control}");
        for fault in [None, Some(TestCudaAllocation::Checkpoint)] {
            if let Some(point) = fault {
                session.fail_next_cuda_allocation(point).unwrap();
            } else {
                session.fail_next_prefill_allocation().unwrap();
            }
            let failed = request(&mut session, stream);
            assert!(failed.starts_with("HTTP/1.1 503 "), "{failed}");
            assert!(failed.contains("device memory unavailable"), "{failed}");
            let retry = request(&mut session, stream);
            assert!(retry.starts_with("HTTP/1.1 200 "), "{retry}");
            assert_eq!(
                retry.split_once("\r\n\r\n").unwrap().1,
                control.split_once("\r\n\r\n").unwrap().1
            );
            recovered += 1;
        }
    }
    session
        .fail_next_cuda_allocation(TestCudaAllocation::Graph)
        .unwrap();
    let failed = request(&mut session, false);
    assert!(failed.starts_with("HTTP/1.1 503 "), "{failed}");
    let retry = request(&mut session, false);
    assert!(retry.starts_with("HTTP/1.1 200 "), "{retry}");
    recovered += 1;
    println!(
        "qwenstein test evidence {}",
        json!({"fault_status": 503, "retry_status": 200, "recovered": recovered})
    );
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned GGUF, fitted A2 at 128K and exclusive RTX Ada GPU"]
fn boolean_prefix_checkpoint_ownership() -> io::Result<()> {
    let shard = |name| std::path::PathBuf::from(std::env::var_os(name).unwrap());
    let model = Arc::new(Model::open(&shard("QWEN_SHARD1"), &shard("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let mut session = Session::load_exact_fitted_server(model.clone(), &weights, 131072)?;
    assert_eq!(session.fitted_reserve(), Some([8, 16, 8]));
    let mut turns = TurnSlot {
        boolean_prefix_checkpoint: true,
        ..TurnSlot::default()
    };
    let prompt: Vec<u32> = (0..8193).map(|i| 220 + i % 7).collect();
    let mut continuation = prompt.clone();
    continuation.extend([221, 222, 223]);
    let cold_prefill = |session: &mut Session<'_>, replay: &Replay| {
        session.prefill_prompt_with_boolean_prefix(
            &prompt,
            false,
            replay.capture_boolean_prefix,
            || Ok(()),
        )
    };
    let anchor = 8192;
    let cold = begin(&mut turns, &mut session, Some("a"), &prompt, [0; 2])?;
    cold_prefill(&mut session, &cold)?;
    assert_eq!(session.saved_boolean_prefix(), Some(anchor));
    finish(&mut turns, &mut session, cold, false)?;
    assert!(turns.owner.is_none());

    let cold = begin(&mut turns, &mut session, Some("a"), &prompt, [0; 2])?;
    assert_eq!(cold.cached_tokens, 0);
    cold_prefill(&mut session, &cold)?;
    finish(
        &mut turns,
        &mut session,
        Replay {
            boolean_converted: true,
            ..cold
        },
        true,
    )?;
    let warm = begin(&mut turns, &mut session, Some("a"), &continuation, [0; 2])?;
    assert_eq!(warm.cached_tokens, anchor);
    let cancelled = session.prefill_prompt(&continuation[anchor..], || {
        Err(io::ErrorKind::Interrupted.into())
    });
    assert_eq!(cancelled.unwrap_err().kind(), io::ErrorKind::Interrupted);
    finish(&mut turns, &mut session, warm, false)?;
    let warm = begin(&mut turns, &mut session, Some("a"), &continuation, [0; 2])?;
    assert_eq!(warm.cached_tokens, anchor);
    session.prefill_prompt(&continuation[anchor..], || Ok(()))?;
    finish(&mut turns, &mut session, warm, true)?;
    assert_eq!(session.saved_boolean_prefix(), None);

    let mut more = continuation.clone();
    more.push(224);
    assert_eq!(
        begin(&mut turns, &mut session, Some("a"), &more, [0; 2])?.cached_tokens,
        continuation.len()
    );
    let new_owner = begin(&mut turns, &mut session, Some("b"), &prompt, [0; 2])?;
    assert_eq!(new_owner.cached_tokens, 0);
    cold_prefill(&mut session, &new_owner)?;
    finish(
        &mut turns,
        &mut session,
        Replay {
            boolean_converted: true,
            ..new_owner
        },
        true,
    )?;
    continuation[anchor - 1] += 1;
    assert_eq!(
        begin(&mut turns, &mut session, Some("b"), &continuation, [0; 2])?.cached_tokens,
        0
    );
    assert_eq!(session.saved_boolean_prefix(), None);
    println!(
        "qwenstein test evidence {}",
        json!({"fault": "cancelled_prefill", "cached": anchor, "changed_history_cached": 0})
    );
    Ok(())
}
