use super::route_log::{ROUTE_BYTES, RouteLog};
use super::*;
use crate::runtime::{
    adapt::{AdaptReplay, Adaptive, set_counts, snapshot_counts},
    cpu_pool::{PrefillTimeout, PrefillWork},
    cpu_rows::RowMode,
};
use crate::{embedding::VOCAB, gguf::Model, ple_hash::row_ids};
#[cfg(test)]
use std::time::Instant;
use std::{
    panic::{self, AssertUnwindSafe},
    path::Path,
    ptr, slice,
    sync::Arc,
};

#[path = "../cache/prompt_cache.rs"]
mod prompt_cache;
#[path = "../cache/prompt_cache_disk.rs"]
mod prompt_cache_disk;
#[path = "../cache/prompt_cache_ram.rs"]
mod prompt_cache_ram;
use prompt_cache::SharedCache;
use prompt_cache_ram::{Kind as CachePoint, RamCache, Source as RamSource};

const INPUT_BYTES: usize = 1408;
const PLE_BYTES: usize = 72;
const PLE_HEADS: usize = 16;
const SAVE: i32 = 0;
const RESTORE: i32 = 1;
const RESET: i32 = 2;
const TIMEOUT: i32 = 4;
const CPU_FAILURE: i32 = 8;
const BATCH_PREFILL_MIN: usize = 64;
const PREFILL_CHUNK: usize = 4096;
const SMALL_PREFILL_CHUNK: usize = PREFILL_CHUNK / 2;
const JOINED_PREFILL_CHUNK: usize = 2 * PREFILL_CHUNK;
pub(in crate::runtime) const MAX_WINDOW: usize = 8;

fn effective_prefill_chunk(capacity: usize, supports: impl Fn(usize) -> bool) -> usize {
    if supports(JOINED_PREFILL_CHUNK) {
        JOINED_PREFILL_CHUNK
    } else if capacity >= PREFILL_CHUNK && !supports(PREFILL_CHUNK) && supports(SMALL_PREFILL_CHUNK)
    {
        SMALL_PREFILL_CHUNK
    } else {
        // A short context or route capture can also disable the 4096-row job.
        PREFILL_CHUNK
    }
}

#[cfg(test)]
#[test]
fn prefill_chunk_respects_admitted_rows() {
    for (capacity, limit, expected) in [
        (3072, 3072, 4096),
        (131_072, 0, 4096),
        (131_072, 8192, 8192),
        (65_536, 4096, 4096),
        (100_000, 2048, 2048),
        (131_072, 4096, 4096),
        (131_072, 2048, 2048),
    ] {
        assert_eq!(effective_prefill_chunk(capacity, |n| n <= limit), expected);
    }
}

impl Context {
    fn prefill_chunk_size(&self, capacity: usize) -> usize {
        effective_prefill_chunk(capacity, |rows| self.uses_prefill_jobs(rows))
    }

    fn uses_prefill_jobs(&self, rows: usize) -> bool {
        i32::try_from(rows)
            .ok()
            .is_some_and(|rows| unsafe { ffi::qw_prefill_uses_jobs(self.0.as_ptr(), rows) != 0 })
    }
}

fn fixed_server_capacity(capacity: u32) -> bool {
    (4096..=262_144).contains(&capacity) || capacity == Session::LONG_CONTEXT
}

#[cfg(test)]
#[test]
fn fixed_server_geometry_covers_the_qualified_range() {
    for capacity in [
        4096, 4097, 8192, 32_768, 65_536, 100_000, 131_072, 196_608, 262_144, 524_288,
    ] {
        assert!(fixed_server_capacity(capacity), "capacity {capacity}");
        assert!(Session::fitted_capacity(capacity, false));
        assert_eq!(
            Session::fitted_capacity(capacity, true),
            matches!(capacity, 131_072 | 262_144)
        );
    }
    for capacity in [4095, 262_145, 524_287, 524_289, 1_048_576] {
        assert!(!fixed_server_capacity(capacity), "capacity {capacity}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned GGUF, a fixed tape and exclusive RTX Ada GPU"]
fn prefill_retry_first_chunk() -> io::Result<()> {
    use sha2::{Digest, Sha256};

    let path = |key| std::path::PathBuf::from(std::env::var_os(key).expect(key));
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let tape: serde_json::Value = serde_json::from_slice(&std::fs::read(path("QWEN_TAPE"))?)?;
    let capacity = tape["capacity"].as_u64().unwrap() as u32;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let decode: Vec<u32> = serde_json::from_value(tape["targets"].clone())?;
    let fresh = || Session::load_exact_fitted_server(Arc::clone(&model), &weights, capacity);
    let chunks = |s: &Session<'_>| {
        let rows = s.prefill_chunk_size();
        assert!(s.uses_prefill_jobs(rows));
        let profile = s.geometry_receipt();
        if profile["profile"] == "8gb"
            && capacity > 65_536
            && s.budget().unwrap().expert_budget_bytes < 1328 * MIB
        {
            assert_eq!(rows, SMALL_PREFILL_CHUNK);
            assert!(!s.uses_prefill_jobs(PREFILL_CHUNK));
        } else if profile["profile"] == "8gb"
            || std::env::var_os("QWENSTEIN_ENGINE_GEOMETRY").is_some_and(|v| v == "fixed-4k")
        {
            assert_eq!(rows, PREFILL_CHUNK);
            assert!(!s.uses_prefill_jobs(JOINED_PREFILL_CHUNK));
        } else {
            assert_eq!(rows, JOINED_PREFILL_CHUNK);
        }
        cold[..2 * rows].split_at(rows)
    };
    let state = |s: &Session<'_>| -> io::Result<_> {
        Ok((
            s.position(),
            s.adapt_journal(),
            snapshot_counts(s.context.0.as_ptr())?,
            s.budget()?.slot_generation,
        ))
    };
    let witness = |s: &mut Session<'_>, first: u32| -> io::Result<_> {
        let mut logits = Vec::new();
        for &id in &decode[..16] {
            let (next, row) = s.step_logits_and_id(id)?;
            let mut hash = Sha256::new();
            for value in row {
                hash.update(value.to_bits().to_le_bytes());
            }
            logits.push((next, format!("{:x}", hash.finalize())));
        }
        Ok((first, logits, state(s)?))
    };
    for (scenario, fault_modes) in [
        ("cold", &[0, 3, 5, 6][..]),
        ("warm", &[0, 3, 5][..]),
        ("second", &[0, 3, 5][..]),
    ] {
        let mut expected = None;
        for &mode in fault_modes {
            // Reset can publish restored slots in the other table. Each arm
            // starts from a fresh session so raw slot epochs are comparable.
            let mut session = fresh()?;
            let (first, second) = chunks(&session);
            let result = session.with_active_workers(|session| {
                let next = match scenario {
                    "cold" => {
                        session.set_cpu_test_mode(mode);
                        session.prefill_prompt(first, || Ok(()))?
                    }
                    "warm" => {
                        session.prefill_prompt(first, || Ok(()))?;
                        session.save_checkpoint()?;
                        session.restore_checkpoint()?;
                        session.set_cpu_test_mode(mode);
                        session.prefill_prompt_with_reuse(&second[..384], true, || Ok(()))?
                    }
                    "second" => session.with_prefill_routes(|s| {
                        s.prefill_chunk(first, false, |_, _| Ok(()))?;
                        s.set_cpu_test_mode(mode);
                        s.prefill_chunk(second, false, |_, _| Ok(()))
                    })?,
                    _ => unreachable!(),
                };
                witness(session, next)
            })?;
            eprintln!(
                "prefill retry witness capacity={capacity} scenario={scenario} mode={mode} first={} hashes=16",
                result.0
            );
            if let Some(expected) = &expected {
                assert!(
                    &result == expected,
                    "{capacity}: {scenario}, mode {mode}, output or A2 state differs"
                );
            } else {
                expected = Some(result);
            }
        }
    }
    fresh()?.with_active_workers(|session| {
        let (first, second) = chunks(session);
        session.with_prefill_routes(|s| {
            s.prefill_chunk(first, false, |_, _| Ok(()))?;
            let before = state(s)?;
            s.set_cpu_test_mode(5);
            s.generation()?.prefill_retry_test_mode = 5;
            let error = s.prefill_chunk(second, false, |_, _| Ok(())).unwrap_err();
            assert!(error.to_string().contains("backend status 4"), "{error}");
            assert_eq!(state(s)?, before);
            eprintln!(
                "prefill retry terminal capacity={capacity} position={}",
                s.position()
            );
            s.set_cpu_test_mode(8);
            let error = s.prefill_chunk(second, false, |_, _| Ok(())).unwrap_err();
            assert!(error.to_string().contains("backend status 8"), "{error}");
            assert_eq!(state(s)?, before);
            Ok(())
        })
    })
}

#[cfg(test)]
#[repr(i32)]
pub(crate) enum TestCudaAllocation {
    Graph = 1,
    Checkpoint = 2,
    WindowEvent = 3,
}

#[repr(C)]
pub(in crate::runtime) struct TokenInput {
    token: u32,
    position: u32,
    embedding: [u8; INPUT_BYTES],
    ple: [[u8; PLE_BYTES]; PLE_HEADS],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(in crate::runtime) struct TokenOutput {
    next: u32,
    error: u32,
    misses: u32,
    prefill_nt: u32,
}

const _: () = assert!(size_of::<TokenInput>() == 2568 && size_of::<TokenOutput>() == 16);

#[derive(Clone, Copy)]
enum Mode {
    Ingest,
    PrefillGreedy,
    Greedy,
    Logits,
}

#[derive(Clone, Copy)]
enum PrefillCall {
    Batch {
        all_logits: bool,
        nt_override: i32,
        #[cfg(test)]
        actual_nt: u32,
    },
    Window {
        head: bool,
    },
}

#[derive(Clone, Copy)]
struct CommittedPrefill {
    start: usize,
    end: usize,
    call: PrefillCall,
}

pub(super) struct Generation {
    input: NonNull<TokenInput>,
    output: NonNull<TokenOutput>,
    pool: Option<CpuPool>,
    mapped: Arc<MappedJob>,
    prefill_work: Option<Arc<PrefillWork>>,
    experts: ExpertSource,
    tokens: Vec<u32>,
    committed_prefill: Vec<CommittedPrefill>,
    replay_inexact: bool,
    #[cfg(test)]
    delay_prefill_replay: bool,
    #[cfg(test)]
    prefill_retry_test_mode: u32,
    pending: Vec<u32>,
    saved: Option<usize>,
    saved_boolean_prefix: bool,
    shared_cache: Option<SharedCache>,
    ram_cache: Option<RamCache>,
    logits: Vec<f32>,
    misses: u32,
    token_timeouts: u64,
    cpu_failures: u64,
    capacity: usize,
    eager: bool,
    continuous: bool,
    synthetic: bool,
    measure_cpu: bool,
    warm_prefill_nt4: bool,
    warm_mode: i32,
    retry_prefill: bool,
    row_mode: RowMode,
    adapt: Option<Adaptive>,
    route_log: Option<(RouteLog, NonNull<[u8; ROUTE_BYTES]>)>,
}

fn checkpoint(context: &Context, op: i32, pos: usize) -> io::Result<()> {
    status(
        unsafe { ffi::qw_checkpoint(context.0.as_ptr(), op, 0, pos as u32) },
        "checkpoint",
    )
}

fn rewind(context: &Context, op: i32, pos: usize) -> io::Result<Option<io::Error>> {
    match checkpoint(context, op, pos) {
        Ok(()) => Ok(None),
        Err(cause) if cause.kind() == io::ErrorKind::OutOfMemory => {
            // A rewind is idempotent. Finish it before reporting a transient error
            // so native and Rust positions still agree for the next request.
            checkpoint(context, op, pos)?;
            Ok(Some(cause))
        }
        Err(cause) => Err(cause),
    }
}

fn set_eager(context: &Context, eager: bool) -> io::Result<()> {
    status(
        unsafe { ffi::qw_set_eager(context.0.as_ptr(), i32::from(eager)) },
        "set execution mode",
    )
}

fn row<const N: usize>(data: &[u8], id: u32) -> &[u8; N] {
    let start = id as usize * N;
    data[start..start + N].try_into().unwrap()
}

pub(super) fn token_input(
    plan: &Plan<'_>,
    position: usize,
    token: u32,
    previous: [Option<u32>; 2],
) -> io::Result<TokenInput> {
    Ok(TokenInput {
        token,
        position: position as u32,
        embedding: *row::<INPUT_BYTES>(plan.embedding, token),
        ple: row_ids(token, previous)?.map(|id| *row::<PLE_BYTES>(plan.ple_embedding, id)),
    })
}

struct PrefillCallback<F> {
    call: F,
    error: Option<io::Error>,
}

unsafe extern "C" fn prefill_logits<F>(
    user: *mut c_void,
    rows: *const f32,
    first: i32,
    count: i32,
) -> i32
where
    F: FnMut(usize, &[f32]) -> io::Result<()>,
{
    // The synchronous native call owns these pinned rows only until this callback returns.
    let callback = unsafe { &mut *user.cast::<PrefillCallback<F>>() };
    let logits = unsafe { slice::from_raw_parts(rows, count as usize * VOCAB) };
    match panic::catch_unwind(AssertUnwindSafe(|| (callback.call)(first as usize, logits))) {
        Ok(Ok(())) => 0,
        Ok(Err(error)) => {
            callback.error = Some(error);
            1
        }
        Err(_) => {
            callback.error = Some(io::Error::other("panic in prefill logit callback"));
            1
        }
    }
}

impl Generation {
    fn open(
        context: &Context,
        experts: ExpertSource,
        capacity: u32,
        eager: bool,
    ) -> io::Result<Self> {
        set_eager(context, eager)?;
        let context = context.0.as_ptr();
        let mut input = ptr::null_mut();
        let mut output = ptr::null_mut();
        status(
            unsafe { ffi::qw_token_io(context, &mut input, &mut output) },
            "map token I/O",
        )?;
        let input = NonNull::new(input).ok_or_else(|| io::Error::other("missing input mapping"))?;
        let output =
            NonNull::new(output).ok_or_else(|| io::Error::other("missing output mapping"))?;
        let mapped = MappedJob::allocate()?;
        status(
            unsafe { ffi::qw_set_doorbells(context, mapped.pointer(), size_of::<QvJob>()) },
            "attach mapped job",
        )?;
        let pool = CpuPool::start_with_source(Arc::clone(&mapped), experts.clone())?;
        let route_log = if let Some(file) = std::env::var_os("QWENSTEIN_ENGINE_ROUTE_LOG") {
            let mut receipt = ptr::null();
            status(
                unsafe { ffi::qw_set_route_capture(context, 1, &mut receipt) },
                "enable route capture",
            )?;
            let receipt = NonNull::new(receipt.cast_mut().cast())
                .ok_or_else(|| io::Error::other("missing route receipt"))?;
            Some((RouteLog::open(Path::new(&file))?, receipt))
        } else {
            None
        };
        Ok(Self {
            input,
            output,
            pool: Some(pool),
            mapped,
            prefill_work: None,
            experts,
            tokens: Vec::with_capacity(capacity as usize),
            committed_prefill: Vec::new(),
            replay_inexact: false,
            #[cfg(test)]
            delay_prefill_replay: false,
            #[cfg(test)]
            prefill_retry_test_mode: 0,
            pending: Vec::new(),
            saved: None,
            saved_boolean_prefix: false,
            shared_cache: None,
            ram_cache: None,
            logits: vec![0.0; VOCAB],
            misses: 0,
            token_timeouts: 0,
            cpu_failures: 0,
            capacity: capacity as usize,
            eager,
            continuous: false,
            synthetic: false,
            measure_cpu: false,
            warm_prefill_nt4: false,
            warm_mode: 0,
            retry_prefill: std::env::var_os("QWENSTEIN_ENGINE_PREFILL_RETRY")
                .is_none_or(|v| v != "0"),
            row_mode: RowMode::Control,
            adapt: None,
            route_log,
        })
    }

    fn inputs(&mut self, plan: &Plan<'_>, position: usize, token: u32) -> io::Result<()> {
        let prev = [1, 2].map(|back| position.checked_sub(back).map(|i| self.tokens[i]));
        let rows = row_ids(token, prev)?;
        // The sole session owner has fenced the previous GPU consumer.
        let dest = unsafe { self.input.as_mut() };
        dest.token = token;
        dest.position = position as u32;
        dest.embedding
            .copy_from_slice(row::<INPUT_BYTES>(plan.embedding, token));
        for (entry, id) in dest.ple.iter_mut().zip(rows) {
            entry.copy_from_slice(row::<PLE_BYTES>(plan.ple_embedding, id));
        }
        Ok(())
    }

    fn run(&mut self, context: &Context, mode: Mode) -> i32 {
        let input = self.input.as_ptr();
        let output = self.output.as_ptr();
        // The native call waits for all consumers and for any output transfer.
        let code = unsafe {
            match mode {
                Mode::Ingest => ffi::qw_ingest(context.0.as_ptr(), input, output),
                Mode::Greedy | Mode::PrefillGreedy => {
                    ffi::qw_decode(context.0.as_ptr(), input, output, ptr::null_mut())
                }
                Mode::Logits => {
                    ffi::qw_decode(context.0.as_ptr(), input, output, self.logits.as_mut_ptr())
                }
            }
        };
        if code == TIMEOUT
            && let Some(pool) = &self.pool
        {
            pool.log_timeout();
        }
        code
    }

    fn recover(&mut self, context: &Context, plan: &Plan<'_>) -> io::Result<()> {
        let old = self
            .pool
            .take()
            .ok_or_else(|| io::Error::other("missing CPU pool"))?;
        old.idle();
        drop(old);
        let anchor = if let Some(saved) = self.saved {
            checkpoint(context, RESTORE, saved)?;
            saved
        } else {
            checkpoint(context, RESET, 0)?;
            0
        };
        let continuous = self.continuous;
        self.continuous = true;
        let replay = (|| {
            let restarted =
                CpuPool::start_with_source(Arc::clone(&self.mapped), self.experts.clone())?;
            restarted.row_mode(self.row_mode)?;
            #[cfg(test)]
            if std::mem::take(&mut self.delay_prefill_replay) {
                restarted.set_cpu_test_mode(3);
            }
            restarted.activate();
            self.pool = Some(restarted);
            self.replay_committed(context, plan, anchor)
        })();
        self.continuous = continuous;
        if let Err(error) = replay {
            self.rollback_recovery(context)?;
            return Err(error);
        }
        Ok(())
    }

    fn replay_committed(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        anchor: usize,
    ) -> io::Result<()> {
        if anchor < self.tokens.len() && self.replay_inexact {
            return Err(io::Error::other(
                "cannot exactly replay history after the checkpoint",
            ));
        }
        let ctx = context.0.as_ptr();
        let mut adapt_replay = match (&mut self.adapt, &self.experts) {
            (Some(adapt), ExpertSource::Arena(arena)) => {
                Some(adapt.begin_replay(ctx, arena, anchor)?)
            }
            _ => None,
        };
        let mut position = anchor;
        for index in 0..self.committed_prefill.len() {
            let chunk = self.committed_prefill[index];
            self.replay_ingest(context, plan, position, chunk.start, &mut adapt_replay)?;
            self.replay_layout(context, &mut adapt_replay, chunk.start)?;
            let rows =
                self.token_rows_at(plan, chunk.start, &self.tokens[chunk.start..chunk.end])?;
            match chunk.call {
                PrefillCall::Batch {
                    all_logits,
                    nt_override,
                    ..
                } => {
                    self.run_batch_prefill(
                        context,
                        &rows,
                        all_logits,
                        nt_override,
                        false,
                        |_, _| Ok(()),
                    )?;
                }
                PrefillCall::Window { head } => {
                    self.run_short_window(context, &rows, head, false)?;
                }
            }
            position = chunk.end;
        }
        let frontier = self.tokens.len();
        self.replay_ingest(context, plan, position, frontier, &mut adapt_replay)?;
        self.replay_layout(context, &mut adapt_replay, frontier)?;
        if let (Some(adapt), ExpertSource::Arena(arena), Some(replay)) =
            (&mut self.adapt, &self.experts, adapt_replay)
        {
            adapt.finish_replay(ctx, arena, replay)?;
        }
        Ok(())
    }

    fn replay_layout(
        &mut self,
        context: &Context,
        replay: &mut Option<AdaptReplay>,
        position: usize,
    ) -> io::Result<()> {
        if let (Some(adapt), ExpertSource::Arena(arena), Some(replay)) =
            (&mut self.adapt, &self.experts, replay)
        {
            adapt.replay_at(context.0.as_ptr(), arena, replay, position)?;
        }
        Ok(())
    }

    fn replay_ingest(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        start: usize,
        end: usize,
        adapt_replay: &mut Option<AdaptReplay>,
    ) -> io::Result<()> {
        for i in start..end {
            self.replay_layout(context, adapt_replay, i)?;
            self.inputs(plan, i, self.tokens[i])?;
            status(self.run(context, Mode::Ingest), "replay committed token")?;
        }
        Ok(())
    }

    fn clear_prefill_replay(&mut self) {
        self.committed_prefill.clear();
        self.replay_inexact = false;
    }

    fn rollback_recovery(&mut self, context: &Context) -> io::Result<()> {
        if let Some(pool) = &self.pool {
            pool.idle();
        }
        let (operation, anchor) = self.saved.map_or((RESET, 0), |saved| (RESTORE, saved));
        if let Err(error) = checkpoint(context, operation, anchor) {
            self.pool.take();
            return Err(error);
        }
        self.tokens.truncate(anchor);
        self.clear_prefill_replay();
        self.misses = 0;
        if let (Some(adapt), ExpertSource::Arena(arena)) = (&mut self.adapt, &self.experts) {
            adapt.restore(context.0.as_ptr(), arena, anchor)?;
        }
        Ok(())
    }

    fn retry(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        position: usize,
        token: u32,
        mode: Mode,
    ) -> io::Result<i32> {
        if !self.eager {
            set_eager(context, true)?;
        }
        let outcome = (|| {
            self.recover(context, plan)?;
            self.inputs(plan, position, token)?;
            if self.measure_cpu {
                self.pool.as_ref().unwrap().measure_token();
            }
            let code = self.run(context, mode);
            if code != 0 {
                self.rollback_recovery(context)?;
            }
            Ok(code)
        })();
        if self.eager {
            return outcome;
        }
        let restored = set_eager(context, false);
        let code = outcome?;
        restored?;
        Ok(code)
    }

    fn step(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        token: u32,
        mode: Mode,
    ) -> io::Result<u32> {
        let position = self.tokens.len();
        if position >= self.capacity || token as usize >= VOCAB {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "token or position out of range",
            ));
        }
        self.inputs(plan, position, token)?;
        if let Some(adapt) = &mut self.adapt {
            adapt.advance(context.0.as_ptr(), position, false)?;
        }
        let pool = self
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?;
        if self.measure_cpu {
            pool.measure_token();
        }
        pool.activate();
        let result = (|| {
            let mut code = self.run(context, mode);
            if matches!(code, TIMEOUT | CPU_FAILURE) && !self.synthetic {
                if code == TIMEOUT {
                    self.token_timeouts += 1;
                } else {
                    self.cpu_failures += 1;
                }
                code = self.retry(context, plan, position, token, mode)?;
            }
            status(code, "execute token")?;
            let output = unsafe { self.output.as_ptr().read_volatile() };
            self.tokens.push(token);
            self.misses = output.misses;
            if let Some((log, receipt)) = &mut self.route_log {
                // The successful native step has fenced the device writes.
                let ids = unsafe { receipt.as_ptr().read_volatile() };
                log.record(matches!(mode, Mode::Greedy | Mode::Logits), &ids)?;
            }
            if let (Some(adapt), ExpertSource::Arena(arena)) = (&mut self.adapt, &self.experts) {
                adapt.observe(context.0.as_ptr(), arena, position)?;
            }
            Ok(output.next)
        })();
        if (!self.continuous || result.is_err())
            && let Some(pool) = &self.pool
        {
            pool.idle();
        }
        result
    }

    fn token_rows(&self, plan: &Plan<'_>, ids: &[u32]) -> io::Result<Vec<TokenInput>> {
        self.token_rows_at(plan, self.tokens.len(), ids)
    }

    fn token_rows_at(
        &self,
        plan: &Plan<'_>,
        base: usize,
        ids: &[u32],
    ) -> io::Result<Vec<TokenInput>> {
        ids.iter()
            .enumerate()
            .map(|(index, &id)| {
                let position = base + index;
                let previous = [1, 2].map(|back| {
                    position.checked_sub(back).map(|i| {
                        if i < base {
                            self.tokens[i]
                        } else {
                            ids[i - base]
                        }
                    })
                });
                token_input(plan, position, id, previous)
            })
            .collect()
    }

    fn window(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        ids: &[u32],
        next: &mut [u32],
        logits: Option<&mut [f32]>,
        tentative: bool,
    ) -> io::Result<()> {
        let k = ids.len();
        if !(2..=MAX_WINDOW).contains(&k)
            || !self.pending.is_empty()
            || k > self.capacity - self.tokens.len()
            || ids.iter().any(|&id| id as usize >= VOCAB)
            || next.len() != k
            || logits.as_ref().is_some_and(|rows| rows.len() != k * VOCAB)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid window buffers",
            ));
        }
        let rows = self.token_rows(plan, ids)?;
        let pool = self
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?;
        pool.activate();
        let mut output = TokenOutput::default();
        let ctx = context.0.as_ptr();
        let code = unsafe {
            match (tentative, logits) {
                (true, logits) => ffi::qw_window_begin(
                    ctx,
                    rows.as_ptr(),
                    k as i32,
                    next.as_mut_ptr(),
                    &mut output,
                    logits.map_or(ptr::null_mut(), |rows| rows.as_mut_ptr()),
                ),
                (false, Some(logits)) => ffi::qw_window_logits(
                    ctx,
                    rows.as_ptr(),
                    k as i32,
                    next.as_mut_ptr(),
                    &mut output,
                    logits.as_mut_ptr(),
                ),
                (false, None) => {
                    ffi::qw_window(ctx, rows.as_ptr(), k as i32, next.as_mut_ptr(), &mut output)
                }
            }
        };
        if code == TIMEOUT {
            pool.log_timeout();
        }
        if !self.continuous || code != 0 {
            pool.idle();
        }
        status(code, "run verification window")?;
        if tentative {
            self.pending.extend_from_slice(ids);
        } else {
            self.tokens.extend_from_slice(ids);
            self.replay_inexact = true;
            self.misses = output.misses;
        }
        Ok(())
    }

    fn short_prefill(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        ids: &[u32],
        logits: bool,
    ) -> io::Result<u32> {
        if !(1..BATCH_PREFILL_MIN).contains(&ids.len())
            || !self.pending.is_empty()
            || ids.len() > self.capacity - self.tokens.len()
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid short suffix",
            ));
        }
        let mut chunks = ids.chunks(MAX_WINDOW).peekable();
        let mut next = 0;
        while let Some(chunk) = chunks.next() {
            let head = chunks.peek().is_none();
            if chunk.len() == 1 {
                let mode = if logits { Mode::Logits } else { Mode::Greedy };
                next = self.step(context, plan, chunk[0], mode)?;
                continue;
            }
            let rows = self.token_rows(plan, chunk)?;
            if let Some(adapt) = &mut self.adapt {
                adapt.advance(context.0.as_ptr(), self.tokens.len(), true)?;
            }
            let output = self.run_short_window(context, &rows, head, logits)?;
            next = self.commit_prefill(chunk, PrefillCall::Window { head }, output);
        }
        Ok(next)
    }

    fn run_short_window(
        &mut self,
        context: &Context,
        rows: &[TokenInput],
        head: bool,
        logits: bool,
    ) -> io::Result<TokenOutput> {
        let pool = self
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?;
        pool.activate();
        let mut output = TokenOutput::default();
        let destination = if head && logits {
            self.logits.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let code = unsafe {
            ffi::qw_window_prefill(
                context.0.as_ptr(),
                rows.as_ptr(),
                rows.len() as i32,
                i32::from(head),
                &mut output,
                destination,
            )
        };
        if code == TIMEOUT {
            pool.log_timeout();
        }
        if !self.continuous || code != 0 {
            pool.idle();
        }
        // A failed window leaves the native state dirty. The caller must restore
        // the checkpoint before restoring the adaptive table and its counts.
        status(code, "run short suffix window")?;
        Ok(output)
    }

    fn activate_prefill(&self) -> io::Result<&CpuPool> {
        let pool = self
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?;
        let work = self
            .prefill_work
            .as_ref()
            .ok_or_else(|| io::Error::other("prefill storage unavailable"))?;
        pool.activate_prefill(work);
        Ok(pool)
    }

    fn prefill<F>(
        &mut self,
        context: &Context,
        plan: &Plan<'_>,
        ids: &[u32],
        all_logits: bool,
        nt_override: i32,
        mut callback: F,
    ) -> io::Result<u32>
    where
        F: FnMut(usize, &[f32]) -> io::Result<()>,
    {
        let base = self.tokens.len();
        if ids.is_empty()
            || ids.len() > self.capacity - base
            || ids.len() > context.prefill_chunk_size(self.capacity)
            || ids.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefill token or length out of range",
            ));
        }
        let rows = self.token_rows(plan, ids)?;
        if let Some(adapt) = &mut self.adapt {
            adapt.advance(context.0.as_ptr(), base, true)?;
        }
        let first = self.run_batch_prefill(
            context,
            &rows,
            all_logits,
            nt_override,
            self.retry_prefill,
            &mut callback,
        );
        let output = match first {
            Err(error) if self.retry_prefill => {
                let Some(timeout) = error
                    .get_ref()
                    .and_then(|cause| cause.downcast_ref::<PrefillTimeout>())
                else {
                    return Err(error);
                };
                // Native rollback fenced both streams and the job acknowledged
                // completion. Stop the old pool before restarting on the same mapping.
                drop(self.pool.take());
                let restarted =
                    CpuPool::start_with_source(Arc::clone(&self.mapped), self.experts.clone())?;
                restarted.row_mode(self.row_mode)?;
                #[cfg(test)]
                restarted.set_cpu_test_mode(std::mem::take(&mut self.prefill_retry_test_mode));
                self.pool = Some(restarted);
                eprintln!(
                    "prefill retry {}",
                    serde_json::json!({
                        "class": timeout.class, "job": timeout.job, "layer": timeout.layer, "position": base,
                    })
                );
                self.run_batch_prefill(context, &rows, all_logits, nt_override, true, callback)?
            }
            result => result?,
        };
        let call = PrefillCall::Batch {
            all_logits,
            nt_override,
            #[cfg(test)]
            actual_nt: output.prefill_nt,
        };
        Ok(self.commit_prefill(ids, call, output))
    }

    fn run_batch_prefill<F>(
        &self,
        context: &Context,
        rows: &[TokenInput],
        all_logits: bool,
        nt_override: i32,
        cancel_on_timeout: bool,
        callback: F,
    ) -> io::Result<TokenOutput>
    where
        F: FnMut(usize, &[f32]) -> io::Result<()>,
    {
        let ctx = context.0.as_ptr();
        let counts = self
            .adapt
            .as_ref()
            .map(|_| snapshot_counts(ctx))
            .transpose()?;
        let pool = self.activate_prefill()?;
        let mut callback = PrefillCallback {
            call: callback,
            error: None,
        };
        let mut output = TokenOutput::default();
        let code = unsafe {
            ffi::qw_prefill_with_nt(
                context.0.as_ptr(),
                rows.as_ptr(),
                rows.len() as i32,
                i32::from(all_logits),
                nt_override,
                prefill_logits::<F>,
                (&mut callback as *mut PrefillCallback<F>).cast(),
                &mut output,
            )
        };
        let timed_out = if code == TIMEOUT {
            let work = self.prefill_work.as_deref().expect("active prefill work");
            let timeout = pool.log_prefill_timeout(work);
            if cancel_on_timeout {
                pool.cancel_prefill();
            } else {
                pool.finish_prefill(false);
            }
            Some((timeout, work))
        } else {
            pool.finish_prefill(self.continuous && code == 0);
            None
        };
        if code != 0
            && let Some(counts) = counts
        {
            set_counts(ctx, &counts)?;
        }
        if let Some(error) = callback.error {
            return Err(error);
        }
        if cancel_on_timeout && let Some((timeout, work)) = timed_out {
            if work.failed(timeout.job) {
                status(CPU_FAILURE, "execute prefill")?;
            }
            return Err(io::Error::other(timeout));
        }
        status(code, "execute prefill")?;
        Ok(output)
    }

    fn commit_prefill(&mut self, ids: &[u32], call: PrefillCall, output: TokenOutput) -> u32 {
        let start = self.tokens.len();
        self.tokens.extend_from_slice(ids);
        self.committed_prefill.push(CommittedPrefill {
            start,
            end: self.tokens.len(),
            call,
        });
        self.misses = output.misses;
        output.next
    }
}

impl<'a> Session<'a> {
    #[cfg(test)]
    pub(super) fn with_prefill_diagnostic_workers<R>(
        &mut self,
        run: impl FnOnce(*mut std::ffi::c_void) -> io::Result<R>,
    ) -> io::Result<R> {
        let pool = self
            .generation
            .as_ref()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?
            .activate_prefill()?;
        let result = run(self.context.0.as_ptr());
        pool.finish_prefill(false);
        result
    }

    pub(crate) fn prefill_chunk_size(&self) -> usize {
        let capacity = self.generation.as_ref().map_or(0, |g| g.capacity);
        self.context.prefill_chunk_size(capacity)
    }

    pub(in crate::runtime) fn uses_prefill_jobs(&self, rows: usize) -> bool {
        self.context.uses_prefill_jobs(rows)
    }

    #[cfg(test)]
    pub(in crate::runtime) fn prefill_mixed_for_test(
        &mut self,
        ids: &[u32],
        out: &mut [f32],
    ) -> io::Result<u32> {
        assert_eq!(out.len(), ids.len() * 3 * crate::embedding::WIDTH);
        let ctx = self.context.0.as_ptr();
        status(
            unsafe { ffi::qw_prefill_mixed_probe(ctx, out.as_mut_ptr(), ids.len() as i32) },
            "start prefill capture",
        )?;
        let result = self.prefill_chunk(ids, false, |_, _| Ok(()));
        let stopped = status(
            unsafe { ffi::qw_prefill_mixed_probe(ctx, ptr::null_mut(), 0) },
            "stop prefill capture",
        );
        stopped.and(result)
    }

    #[cfg(test)]
    pub(crate) fn fail_next_prefill_allocation(&self) -> io::Result<()> {
        status(
            unsafe { ffi::qw_test_prefill_allocation_failure(self.context.0.as_ptr()) },
            "arm prefill allocation test",
        )
    }

    #[cfg(test)]
    pub(crate) fn fail_next_cuda_allocation(&self, point: TestCudaAllocation) -> io::Result<()> {
        status(
            unsafe {
                ffi::qw_test_runtime_allocation_failure(self.context.0.as_ptr(), point as i32)
            },
            "arm CUDA allocation test",
        )
    }

    #[cfg(test)]
    pub(crate) fn simulate_prefill_cpu_stall(&self) {
        self.generation
            .as_ref()
            .unwrap()
            .pool
            .as_ref()
            .unwrap()
            .set_cpu_test_mode(3);
    }

    #[cfg(test)]
    pub(super) fn simulate_prefill_replay_cpu_stall(&mut self) {
        self.generation().unwrap().delay_prefill_replay = true;
    }

    pub(crate) fn load_decode(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
    ) -> io::Result<Self> {
        Self::load_selected(
            model,
            weights,
            capacity,
            eager,
            &Placement::control(),
            false,
        )
    }

    pub(in crate::runtime) fn load_selected(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        placement: &Placement,
        adapt: bool,
    ) -> io::Result<Self> {
        Self::load_configured(
            model, weights, capacity, eager, placement, adapt, 1, false, None,
        )
    }

    fn load_configured(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        placement: &Placement,
        adapt: bool,
        max_window: u32,
        rollback: bool,
        expert_limit: Option<u64>,
    ) -> io::Result<Self> {
        Self::load_configured_inner(
            model,
            weights,
            capacity,
            eager,
            placement,
            adapt,
            max_window,
            rollback,
            expert_limit,
            None,
            false,
            AutoVram::Disabled,
        )
    }

    fn load_configured_inner(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        placement: &Placement,
        adapt: bool,
        max_window: u32,
        rollback: bool,
        expert_limit: Option<u64>,
        fitted_hc0: Option<bool>,
        fixed_geometry: bool,
        expand: AutoVram,
    ) -> io::Result<Self> {
        let warm_prefill_nt4 = warm_prefill_nt4(adapt)?;
        let placement = if adapt && fitted_hc0.is_none() {
            placement.clone().adaptive()
        } else {
            placement.clone()
        };
        // Select from total VRAM before registering weights. Native admission
        // measures free memory separately after preparing the CUDA workspaces.
        let mut compact = 0;
        let mut total_bytes = 0;
        status(
            unsafe { ffi::qw_device_memory(&mut compact, &mut total_bytes) },
            "check CUDA device",
        )?;
        if fixed_geometry && capacity == Self::LONG_CONTEXT {
            Geometry::check_long_context_device(total_bytes)?;
        }
        let override_value = std::env::var_os("QWENSTEIN_ENGINE_GEOMETRY");
        let policy = Geometry::select(
            fixed_geometry,
            compact != 0,
            capacity,
            override_value.as_deref(),
        )?;
        if policy != Geometry::Floating && (!placement.host_arena || expert_limit.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fixed geometry requires a host expert arena without a separate expert cap",
            ));
        }
        let plan = Plan::read(weights)?;
        let experts = if placement.host_arena {
            let mut arena = ExpertArena::read(weights, &plan)?;
            arena.register()?;
            eprintln!("host expert arena: {}", arena.timings());
            ExpertSource::Arena(Arc::new(arena))
        } else {
            ExpertSource::Mapping(model)
        };
        // On an upload or startup error the CUDA context fences its streams
        // before the local expert owner can release the registered pages.
        let arena = match &experts {
            ExpertSource::Arena(arena) => Some(arena.as_ref()),
            _ => None,
        };
        let attempt = |plan, policy, expanded: &mut bool| {
            let context = Context::open_window(
                capacity,
                max_window,
                rollback,
                arena.is_some(),
                expert_limit,
                fitted_hc0.unwrap_or(false),
                policy,
            )?;
            *expanded = context.1.as_ref().is_some_and(GeometryAdmission::expanded);
            let mut placement = placement.clone();
            let (mut session, reference) = Self::load_layers(
                plan,
                capacity,
                context,
                arena,
                &mut placement,
                expert_limit,
                fitted_hc0,
            )?;
            let mut generation =
                Generation::open(&session.context, experts.clone(), capacity, eager)?;
            generation.warm_prefill_nt4 = warm_prefill_nt4;
            if fitted_hc0 == Some(false)
                && !warm_prefill_nt4
                && std::env::var_os("QWEN_ON_DEMAND").is_some_and(|value| value == "1")
            {
                generation.warm_mode = 2;
            }
            if arena.is_some() {
                let work = PrefillWork::allocate()?;
                work.bind(session.context.0.as_ptr())?;
                generation.prefill_work = Some(work);
            }
            if adapt {
                let context = session.context.0.as_ptr();
                let mut adaptive = Adaptive::new(context, &placement, *expanded)?;
                if let Some(reference) = reference {
                    status(
                        unsafe {
                            ffi::qw_baseline_fitted_residency(
                                context,
                                reference.slots.as_ptr().cast(),
                                reference.counts.as_ptr(),
                                reference.budget,
                            )
                        },
                        "configure fitted static expert arithmetic reference",
                    )?;
                    adaptive.disable_prefill_learning();
                }
                generation.adapt = Some(adaptive);
            }
            session.generation = Some(generation);
            if *expanded && session.budget()?.vram_free_bytes < (700 + 160) * MIB {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "expanded plan lost first-forward headroom after loading",
                ));
            }
            Ok(session)
        };
        // Only the bundled fitted server reaches this path. Reuse the registered
        // source across retries, never a partially loaded context or slot map.
        let mut expanded = false;
        if fitted_hc0 == Some(false)
            && override_value.is_none()
            && let Some(ceiling) = expanded_ceiling(capacity, total_bytes, expand)
        {
            eprintln!(
                "experimental Auto VRAM ({expand:?}): {} MiB total, {capacity} tokens. Set QWENSTEIN_ENGINE_AUTO_VRAM=0 to disable.",
                total_bytes / MIB
            );
            match attempt(plan, Geometry::Expanded { ceiling }, &mut expanded) {
                Err(e) if expanded && e.kind() == io::ErrorKind::OutOfMemory => {
                    eprintln!(
                        "auto-vram v1: post-admission resource failure, retrying original fitted plan: {e}"
                    );
                    return attempt(Plan::read(weights)?, policy, &mut expanded);
                }
                result => return result,
            }
        }
        attempt(plan, policy, &mut expanded)
    }

    pub(crate) fn load_profile(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        profile: Option<&Path>,
        adapt: bool,
    ) -> io::Result<Self> {
        Self::load_selected(
            model,
            weights,
            capacity,
            eager,
            &Placement::profile(profile)?,
            adapt,
        )
    }

    pub(crate) fn load_server(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        profile: Option<&Path>,
        adapt: bool,
    ) -> io::Result<Self> {
        let mut placement = Placement::profile(profile)?;
        placement.host_arena = true;
        Self::load_configured_inner(
            model,
            weights,
            capacity,
            eager,
            &placement,
            adapt,
            MAX_WINDOW as u32,
            false,
            None,
            None,
            fixed_server_capacity(capacity),
            AutoVram::Disabled,
        )
    }

    #[cfg(test)]
    pub(crate) fn load_fitted_server(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
    ) -> io::Result<Self> {
        Self::load_fitted_server_with_hc0(model, weights, capacity, true, AutoVram::Disabled)
    }

    #[cfg(test)]
    pub(crate) fn load_exact_fitted_server(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
    ) -> io::Result<Self> {
        Self::load_fitted_server_policy(model, weights, capacity, AutoVram::Disabled)
    }

    pub(crate) fn load_fitted_server_policy(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        expand: AutoVram,
    ) -> io::Result<Self> {
        Self::load_fitted_server_with_hc0(model, weights, capacity, false, expand)
    }

    pub(crate) fn fitted_profile_matches() -> io::Result<bool> {
        Placement::default_matches_bundle()
    }

    pub(crate) fn exact_fitted_capacity(capacity: u32) -> bool {
        fixed_server_capacity(capacity)
    }

    fn fitted_capacity(capacity: u32, hc0: bool) -> bool {
        if hc0 {
            matches!(capacity, 131_072 | 262_144)
        } else {
            Self::exact_fitted_capacity(capacity)
        }
    }

    fn load_fitted_server_with_hc0(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        hc0: bool,
        expand: AutoVram,
    ) -> io::Result<Self> {
        if !Self::fitted_capacity(capacity, hc0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fitted A2 is unavailable at this context capacity",
            ));
        }
        if !Placement::default_matches_bundle()? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "experimental fitted A2 requires the bundled expert profile",
            ));
        }
        let session = Self::load_configured_inner(
            model,
            weights,
            capacity,
            false,
            &Placement::bundled_profile()?,
            true,
            MAX_WINDOW as u32,
            false,
            None,
            Some(hc0),
            !hc0,
            expand,
        )?;
        if session.budget()?.vram_free_bytes < 700 * MIB {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "experimental fitted A2 leaves less than 700 MiB of VRAM",
            ));
        }
        Ok(session)
    }

    pub(crate) fn fitted_activity(&self) -> io::Result<(usize, u64)> {
        let swaps = self
            .generation
            .as_ref()
            .and_then(|generation| generation.adapt.as_ref())
            .map_or(0, Adaptive::swaps);
        let mut mapped = 0;
        status(
            unsafe { ffi::qw_baseline_mapped_count(self.context.0.as_ptr(), &mut mapped) },
            "read fitted reference projections",
        )?;
        Ok((swaps, mapped))
    }

    pub(crate) fn fitted_reserve(&self) -> Option<[usize; 3]> {
        self.generation
            .as_ref()?
            .adapt
            .as_ref()
            .map(Adaptive::reserve)
    }

    pub(in crate::runtime) fn load_window_profile(
        model: Arc<Model>,
        weights: &'a MappedWeights<'_>,
        capacity: u32,
        eager: bool,
        profile: Option<&Path>,
        rollback: bool,
    ) -> io::Result<Self> {
        Self::load_configured(
            model,
            weights,
            capacity,
            eager,
            &Placement::profile(profile)?,
            false,
            MAX_WINDOW as u32,
            rollback,
            None,
        )
    }

    pub(in crate::runtime) fn verify_window(
        &mut self,
        ids: &[u32],
        next: &mut [u32],
        logits: Option<&mut [f32]>,
    ) -> io::Result<()> {
        self.generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?
            .window(&self.context, &self.plan, ids, next, logits, false)
    }

    pub(in crate::runtime) fn prefill_short_suffix(
        &mut self,
        ids: &[u32],
        logits: bool,
    ) -> io::Result<(u32, &[f32])> {
        let generation = self
            .generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?;
        let next = generation.short_prefill(&self.context, &self.plan, ids, logits)?;
        Ok((next, if logits { &generation.logits } else { &[] }))
    }

    pub(crate) fn prefill_prompt(
        &mut self,
        ids: &[u32],
        on_ready: impl FnMut() -> io::Result<()>,
    ) -> io::Result<u32> {
        self.prefill_prompt_with_reuse(ids, false, on_ready)
    }

    pub(crate) fn prefill_prompt_with_reuse(
        &mut self,
        ids: &[u32],
        reused_prefix: bool,
        on_ready: impl FnMut() -> io::Result<()>,
    ) -> io::Result<u32> {
        self.prefill_prompt_with_boolean_prefix(ids, reused_prefix, false, on_ready)
    }

    pub(crate) fn prefill_prompt_with_boolean_prefix(
        &mut self,
        ids: &[u32],
        reused_prefix: bool,
        capture_prefix: bool,
        on_ready: impl FnMut() -> io::Result<()>,
    ) -> io::Result<u32> {
        self.prefill_http_prompt(ids, reused_prefix, capture_prefix, [0; 2], on_ready)
    }

    pub(crate) fn prefill_http_prompt(
        &mut self,
        ids: &[u32],
        reused_prefix: bool,
        capture_prefix: bool,
        cuts: [usize; 2],
        mut on_ready: impl FnMut() -> io::Result<()>,
    ) -> io::Result<u32> {
        let base = self.position();
        let generation = self.generation()?;
        if ids.is_empty() || ids.len() > generation.capacity - base {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid prompt suffix length",
            ));
        }
        if base != 0 && generation.saved != Some(base) {
            return Err(io::Error::other(
                "prompt prefill requires the saved frontier",
            ));
        }
        let warm_prefill_nt4 = generation.warm_prefill_nt4;
        let warm_mode = if reused_prefix && base != 0 && (64..=1024).contains(&ids.len()) {
            generation.warm_mode
        } else {
            0
        };
        let route_count = generation.route_log.as_ref().map(|(log, _)| log.count());
        let nt_override = if warm_prefill_nt4
            && reused_prefix
            && base != 0
            && (BATCH_PREFILL_MIN..=512).contains(&ids.len())
            && self.uses_prefill_jobs(ids.len())
        {
            4
        } else {
            0
        };
        if warm_mode != 0 {
            unsafe { ffi::qw_warm_mode(self.context.0.as_ptr(), warm_mode) };
        }
        // Only the batched path produces layer records. Never log tokens or prompts.
        use std::io::Write as _;
        let trace = route_count.is_none()
            && prefill_trace_enabled()
            && self.uses_prefill_jobs(BATCH_PREFILL_MIN);
        let end = base + ids.len();
        if trace {
            let _ = io::stderr().write_all(format!("QWPF1 begin {base} {end}\n").as_bytes());
        }
        let result = self.with_prefill_routes(|session| {
            if route_count.is_some() {
                // The diagnostic file records each input's routes in evaluation order.
                let (&last, prefix) = ids.split_last().unwrap();
                for (i, &token) in prefix.iter().enumerate() {
                    on_ready()?;
                    session.ingest(token)?;
                    if let Some(live) = &mut session.live {
                        live.progress(i + 1);
                    }
                }
                on_ready()?;
                return session.prefill_greedy(last);
            }
            let mut next = 0;
            let chunk_size = session.prefill_chunk_size();
            let boundaries = cuts.into_iter().filter(|&cut| cut > base && cut < end);
            let last_cut = boundaries.clone().last().unwrap_or(base);
            let capture_at = (capture_prefix && base == 0 && end - last_cut >= chunk_size)
                .then(|| last_cut + (end - last_cut) / chunk_size * chunk_size);
            let mut pos = base;
            for boundary in boundaries.chain(std::iter::once(end)) {
                for chunk in ids[pos - base..boundary - base].chunks(chunk_size) {
                    next = if chunk.len() >= BATCH_PREFILL_MIN {
                        session
                            .prefill_chunk_with_nt(chunk, false, nt_override, |_, _| on_ready())?
                    } else {
                        let next = session.prefill_short_suffix(chunk, false)?.0;
                        on_ready()?;
                        next
                    };
                    pos += chunk.len();
                    if let Some(live) = &mut session.live {
                        live.progress(pos - base);
                    }
                    if !reused_prefix && pos < boundary && pos >= 16_384 {
                        session.capture_ram_point(CachePoint::Chunk(cuts))?;
                    }
                    if capture_at == Some(pos) {
                        session.save_checkpoint()?;
                        session.generation()?.saved_boolean_prefix = true;
                    }
                    if trace {
                        let cut = pos == boundary && pos < end;
                        // The RAM marker covers in-loop snapshots. Cuts and request end
                        // are unconditional barriers, even if the cache declines a save.
                        let snapshot = session
                            .generation
                            .as_ref()
                            .and_then(|g| g.ram_cache.as_ref())
                            .is_some_and(|cache| {
                                cache.live.iter().any(|point| point.position == pos)
                            });
                        let marker = format!(
                            "QWPF1 step {pos} {} {} {}\n",
                            u8::from(cut),
                            u8::from(snapshot),
                            u8::from(capture_at == Some(pos))
                        );
                        let _ = io::stderr().write_all(marker.as_bytes());
                    }
                }
                if boundary < end {
                    session.capture_ram_point(CachePoint::Cut(cuts))?;
                    let ctx = session.context.0.as_ptr();
                    let generation = session.generation()?;
                    if let Some(cache) = &mut generation.shared_cache {
                        cache.save(ctx, cuts, pos, generation.adapt.is_some())?;
                    }
                }
            }
            Ok(next)
        });
        if warm_mode != 0 {
            unsafe { ffi::qw_warm_mode(self.context.0.as_ptr(), 0) };
        }
        if result.is_ok() {
            self.capture_ram_point(CachePoint::Prompt)?;
            if trace {
                let _ = io::stderr().write_all(format!("QWPF1 end {end}\n").as_bytes());
            }
        } else {
            let restored = if base == 0 {
                self.reset()
            } else {
                self.restore_checkpoint()
            };
            if let Some(count) = route_count {
                let (log, _) = self.generation()?.route_log.as_mut().unwrap();
                log.rewind(count)?;
            }
            restored?;
        }
        result
    }

    pub(crate) fn with_prefill_routes<T>(
        &mut self,
        prefill: impl FnOnce(&mut Self) -> io::Result<T>,
    ) -> io::Result<T> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if let Some(adapt) = &mut generation.adapt {
            adapt.begin_prefill(ctx, generation.tokens.len())?;
        }
        let result = prefill(self);
        let generation = self.generation()?;
        if let (Some(adapt), ExpertSource::Arena(arena)) =
            (&mut generation.adapt, &generation.experts)
        {
            adapt.finish_prefill(ctx, arena, generation.tokens.len(), result.is_ok())?;
        }
        result
    }

    #[cfg(test)]
    pub(super) fn begin_window(&mut self, ids: &[u32], next: &mut [u32]) -> io::Result<()> {
        self.generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?
            .window(&self.context, &self.plan, ids, next, None, true)
    }

    #[cfg(test)]
    pub(super) fn accept_window(&mut self, accepted: usize) -> io::Result<Option<u32>> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if generation.pending.is_empty() || accepted > generation.pending.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid window acceptance",
            ));
        }
        let pool = generation
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?;
        pool.activate();
        let mut output = TokenOutput::default();
        let code = unsafe { ffi::qw_window_accept(ctx, accepted as i32, &mut output) };
        if code == TIMEOUT {
            pool.log_timeout();
        }
        if !generation.continuous || code != 0 {
            pool.idle();
        }
        let pending = std::mem::take(&mut generation.pending);
        status(code, "accept verification window")?;
        if accepted != 0 {
            generation.tokens.extend_from_slice(&pending[..accepted]);
            generation.replay_inexact = true;
            generation.misses = output.misses;
        }
        Ok((accepted != 0).then_some(output.next))
    }

    #[cfg(test)]
    pub(crate) fn prefill_nt_receipt(
        &self,
        base: usize,
        rows: usize,
        reused: bool,
    ) -> Option<serde_json::Value> {
        let generation = self.generation.as_ref()?;
        let batch = generation
            .committed_prefill
            .iter()
            .rev()
            .take_while(|chunk| chunk.start >= base)
            .filter(|chunk| chunk.end <= base + rows)
            .find_map(|chunk| match chunk.call {
                PrefillCall::Batch {
                    actual_nt,
                    nt_override,
                    ..
                } => Some((actual_nt, nt_override, [chunk.start, chunk.end])),
                PrefillCall::Window { .. } => None,
            });
        let (actual, reason, span) = match batch {
            Some((actual_nt, nt_override, span)) => {
                let reason = if nt_override == 4 {
                    "restored-short-suffix"
                } else if !reused || base == 0 {
                    "no-restored-prefix"
                } else if !(BATCH_PREFILL_MIN..=512).contains(&rows) {
                    "outside-warm-range"
                } else {
                    "warm-nt4-off"
                };
                (Some(actual_nt), reason, Some(span))
            }
            None => (None, "unbatched", None),
        };
        Some(serde_json::json!({
            "base": base, "rows": rows, "reused": reused, "actual_nt": actual, "reason": reason,
            "last_batch": span,
        }))
    }

    pub(crate) fn eager_requested() -> bool {
        std::env::var_os("QWENSTEIN_ENGINE_EAGER").is_some_and(|value| value == "1")
    }

    pub(crate) fn prefill_retry_enabled(&self) -> bool {
        self.generation
            .as_ref()
            .is_some_and(|generation| generation.retry_prefill)
    }

    #[cfg(test)]
    pub(super) fn set_prefill_retry_for_test(&mut self, enabled: bool) {
        self.generation().unwrap().retry_prefill = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_prefill_retry_test_mode(&mut self, mode: u32) {
        self.generation().unwrap().prefill_retry_test_mode = mode;
    }

    pub(crate) fn with_active_workers<R>(
        &mut self,
        run: impl FnOnce(&mut Self) -> io::Result<R>,
    ) -> io::Result<R> {
        let generation = self.generation()?;
        if generation.continuous {
            return run(self);
        }
        let _host_affinity = generation
            .pool
            .as_ref()
            .map(CpuPool::host_affinity)
            .transpose()?
            .flatten();
        generation.continuous = true;
        let result = run(self);
        let generation = self.generation()?;
        generation.continuous = false;
        if let Some(pool) = &generation.pool {
            pool.idle();
        }
        result
    }

    #[cfg(test)]
    pub(super) fn set_eager(&mut self, eager: bool) -> io::Result<()> {
        set_eager(&self.context, eager)?;
        self.generation()?.eager = eager;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn activate_diagnostic_workers(&mut self) -> io::Result<()> {
        self.generation()?
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?
            .activate();
        Ok(())
    }

    fn generation(&mut self) -> io::Result<&mut Generation> {
        self.generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))
    }

    fn token(&mut self, token: u32, mode: Mode) -> io::Result<u32> {
        let generation = self
            .generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?;
        generation.step(&self.context, &self.plan, token, mode)
    }

    pub(crate) fn position(&self) -> usize {
        self.generation
            .as_ref()
            .map_or(0, |generation| generation.tokens.len())
    }

    pub(in crate::runtime) fn recovery_attempts(&mut self) -> io::Result<(u64, u64)> {
        let generation = self.generation()?;
        Ok((generation.token_timeouts, generation.cpu_failures))
    }

    pub(in crate::runtime) fn extend_synthetic_depth(&mut self, depth: u32) -> io::Result<()> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        let prefix = &generation.tokens;
        if prefix.len() < 4 || generation.synthetic {
            return Err(io::Error::other(
                "synthetic depth needs a real fixture prefix",
            ));
        }
        let last = [prefix[prefix.len() - 2], prefix[prefix.len() - 1]];
        status(
            unsafe { ffi::qw_synthetic_depth(ctx, depth) },
            "tile caches to synthetic depth",
        )?;
        let depth = depth as usize;
        generation.tokens.resize(depth, 0);
        generation.tokens[depth - 2..].copy_from_slice(&last);
        generation.saved = None;
        generation.saved_boolean_prefix = false;
        generation.synthetic = true;
        Ok(())
    }

    pub(crate) fn refresh_live(&mut self, boundary: bool) {
        if self.live.is_none() {
            return;
        }
        let ram = boundary.then(|| self.ram_cache_bytes());
        let adaptive = self.generation.as_ref().and_then(|g| g.adapt.as_ref());
        let (rows, swaps, recent) = adaptive.map_or((self.initial_rows, 0, None), |a| {
            (a.sampled_rows(), a.swaps(), Some(a.sampled_demand()))
        });
        if let Some(live) = &mut self.live {
            live.placement(rows, swaps, recent, ram, adaptive);
        }
    }

    pub(crate) fn last_misses(&self) -> u32 {
        self.generation
            .as_ref()
            .map_or(0, |generation| generation.misses)
    }

    pub(in crate::runtime) fn measure_cpu(&mut self, enable: bool) -> io::Result<()> {
        let generation = self.generation()?;
        generation.measure_cpu = enable;
        if !enable && let Some(pool) = &generation.pool {
            pool.stop_measurement();
        }
        Ok(())
    }

    pub(in crate::runtime) fn token_cpu_stats(
        &mut self,
    ) -> io::Result<([u32; crate::runtime::plan::BLOCKS], u64)> {
        self.generation()?
            .pool
            .as_ref()
            .map(CpuPool::token_stats)
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))
    }

    pub(in crate::runtime) fn set_cpu_rows(&mut self, mode: RowMode) -> io::Result<()> {
        let generation = self.generation()?;
        generation
            .pool
            .as_ref()
            .ok_or_else(|| io::Error::other("CPU pool unavailable"))?
            .row_mode(mode)?;
        generation.row_mode = mode;
        Ok(())
    }

    pub(crate) fn ingest(&mut self, token: u32) -> io::Result<()> {
        self.token(token, Mode::Ingest)?;
        Ok(())
    }

    pub(crate) fn step_greedy(&mut self, token: u32) -> io::Result<u32> {
        self.token(token, Mode::Greedy)
    }

    pub(crate) fn prefill_greedy(&mut self, token: u32) -> io::Result<u32> {
        self.token(token, Mode::PrefillGreedy)
    }

    pub(in crate::runtime) fn prefill_chunk(
        &mut self,
        ids: &[u32],
        all_logits: bool,
        on_logits: impl FnMut(usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<u32> {
        self.prefill_chunk_with_nt(ids, all_logits, 0, on_logits)
    }

    fn prefill_chunk_with_nt(
        &mut self,
        ids: &[u32],
        all_logits: bool,
        nt_override: i32,
        on_logits: impl FnMut(usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<u32> {
        let generation = self
            .generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?;
        generation.prefill(
            &self.context,
            &self.plan,
            ids,
            all_logits,
            nt_override,
            on_logits,
        )
    }

    pub(crate) fn step_logits(&mut self, token: u32) -> io::Result<&[f32]> {
        self.token(token, Mode::Logits)?;
        Ok(&self.generation()?.logits)
    }

    #[cfg(test)]
    pub(super) fn step_logits_and_id(&mut self, token: u32) -> io::Result<(u32, &[f32])> {
        let next = self.token(token, Mode::Logits)?;
        Ok((next, &self.generation()?.logits))
    }

    #[cfg(test)]
    pub(super) fn adapt_journal(&self) -> (usize, bool, String) {
        self.generation
            .as_ref()
            .unwrap()
            .adapt
            .as_ref()
            .unwrap()
            .test_journal()
    }

    #[cfg(test)]
    pub(super) fn observe_warm(&mut self) {
        let generation = self.generation().unwrap();
        if generation.warm_mode == 0 {
            generation.warm_mode = 1;
        }
    }

    pub(crate) fn save_checkpoint(&mut self) -> io::Result<()> {
        let position = self.position();
        checkpoint(&self.context, SAVE, position)?;
        // Capture a last prefill or checkpoint-only promotion before save clears the journal.
        self.refresh_live(false);
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if let Some(adapt) = &mut generation.adapt {
            adapt.save(ctx)?;
        }
        generation.saved = Some(position);
        generation.saved_boolean_prefix = false;
        generation.clear_prefill_replay();
        Ok(())
    }

    pub(crate) fn saved_boolean_prefix(&self) -> Option<usize> {
        self.generation
            .as_ref()
            .filter(|generation| generation.saved_boolean_prefix)?
            .saved
    }

    pub(crate) fn restore_checkpoint(&mut self) -> io::Result<()> {
        let saved = self
            .generation()?
            .saved
            .ok_or_else(|| io::Error::other("no saved checkpoint"))?;
        let allocation_error = rewind(&self.context, RESTORE, saved)?;
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        generation.tokens.truncate(saved);
        if let Some(cache) = &mut generation.shared_cache {
            cache.truncate(saved);
        }
        if let Some(cache) = &mut generation.ram_cache {
            cache.truncate(saved);
        }
        generation.clear_prefill_replay();
        if let (Some(adapt), ExpertSource::Arena(arena)) =
            (&mut generation.adapt, &generation.experts)
        {
            adapt.restore(ctx, arena, saved)?;
        }
        // Observe a rollback even if replay reaches the same swap count before the next poll.
        self.refresh_live(false);
        allocation_error.map_or(Ok(()), Err)
    }

    pub(crate) fn restore_prompt_checkpoint(
        &mut self,
        prompt: &[u32],
    ) -> io::Result<Option<usize>> {
        let generation = self.generation()?;
        let Some(saved) = generation.saved.filter(|&saved| {
            saved < prompt.len() && prompt.starts_with(&generation.tokens[..saved])
        }) else {
            return Ok(None);
        };
        self.restore_checkpoint()?;
        Ok(Some(saved))
    }

    pub(crate) fn configure_prompt_cache(&mut self, limit: usize, full: bool) -> io::Result<()> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if full {
            if let Some(staging) = prompt_cache::Staging::for_context(ctx, limit)? {
                if let Some(adapt) = &mut generation.adapt {
                    adapt.enable_cache();
                }
                generation.ram_cache = Some(RamCache::new(staging, limit));
            }
        } else {
            generation.shared_cache = SharedCache::new(ctx, limit)?;
        }
        Ok(())
    }

    pub(crate) fn configure_disk_prompt_cache(
        &mut self,
        dir: &Path,
        requested: Option<usize>,
        policy: &serde_json::Value,
        weights: [&str; 2],
        profile: &Path,
    ) -> io::Result<u64> {
        if requested == Some(0) {
            return Ok(0);
        }
        std::fs::create_dir_all(dir)?;
        let limit = match requested {
            Some(limit) => limit as u64,
            None => (32_u64 << 30).min(prompt_cache_disk::volume_free(dir)? / 10),
        };
        if limit == 0 {
            return Ok(0);
        }
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        let key = prompt_cache_disk::key(policy, weights, profile)?;
        if generation.ram_cache.is_none() {
            let staging = prompt_cache::Staging::for_context(ctx, 256 * (1 << 20))?
                .ok_or_else(|| io::Error::other("disk cache staging exceeds its budget"))?;
            let disk = prompt_cache_disk::Archive::open(
                dir,
                key,
                generation.capacity,
                staging.bytes(),
                limit,
            )?;
            let limit = disk.limit();
            let mut cache = RamCache::new(staging, 0);
            cache.disk = Some(disk);
            generation.ram_cache = Some(cache);
            if let Some(adapt) = &mut generation.adapt {
                adapt.enable_cache();
            }
            return Ok(limit);
        }
        let cache = generation.ram_cache.as_mut().unwrap();
        let disk = prompt_cache_disk::Archive::open(
            dir,
            key,
            generation.capacity,
            cache.staging.bytes(),
            limit,
        )?;
        let limit = disk.limit();
        cache.disk = Some(disk);
        Ok(limit)
    }

    pub(crate) fn default_prompt_cache_ram(model_bytes: usize) -> usize {
        prompt_cache_ram::physical_memory().map_or(0, |(total, _)| {
            prompt_cache_ram::default_ram(total, model_bytes)
        })
    }

    pub(crate) fn ram_cache_active(&self) -> bool {
        self.generation
            .as_ref()
            .is_some_and(|generation| generation.ram_cache.is_some())
    }

    pub(crate) fn ram_checkpoints_active(&self) -> bool {
        self.generation
            .as_ref()
            .and_then(|generation| generation.ram_cache.as_ref())
            .is_some_and(|cache| !cache.disk_only())
    }

    pub(crate) fn ram_cache_bytes(&self) -> usize {
        self.generation
            .as_ref()
            .and_then(|generation| generation.ram_cache.as_ref())
            .map_or(0, RamCache::bytes)
    }

    fn capture_ram_point(&mut self, kind: CachePoint) -> io::Result<()> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if let Some(cache) = &mut generation.ram_cache {
            cache.capture(ctx, &generation.tokens, kind, generation.adapt.as_ref())?;
        }
        Ok(())
    }

    pub(crate) fn publish_ram_answer(&mut self, owner: Option<&str>) -> io::Result<()> {
        self.capture_ram_point(CachePoint::Answer)?;
        if let Some(cache) = &mut self.generation()?.ram_cache {
            cache.set_owner(owner);
        }
        Ok(())
    }

    pub(crate) fn park_ram_prompt(&mut self) -> io::Result<()> {
        let ctx = self.context.0.as_ptr();
        let disk_only = self
            .generation()?
            .ram_cache
            .as_ref()
            .is_some_and(RamCache::disk_only);
        let generation = self.generation()?;
        let frontier = generation
            .saved
            .filter(|_| !generation.saved_boolean_prefix);
        if disk_only && let Some(saved) = frontier {
            if saved != self.position() {
                self.restore_checkpoint()?;
            }
            let generation = self.generation()?;
            generation.ram_cache.as_mut().unwrap().persist_frontier(
                ctx,
                &generation.tokens,
                generation.adapt.as_ref(),
            )?;
            return Ok(());
        }
        let generation = self.generation()?;
        if let Some(cache) = &mut generation.ram_cache {
            cache.park(ctx, &generation.tokens, 0)?;
        }
        Ok(())
    }

    pub(crate) fn flush_prompt_cache(&mut self) -> io::Result<()> {
        self.park_ram_prompt()?;
        if let Some(cache) = &mut self.generation()?.ram_cache {
            cache.flush();
        }
        Ok(())
    }

    pub(crate) fn discard_ram_suffix(&mut self) -> io::Result<()> {
        if self.generation()?.saved.is_some() {
            self.restore_checkpoint()
        } else {
            self.reset()
        }
    }

    pub(crate) fn restore_ram_prompt(
        &mut self,
        prompt: &[u32],
        cuts: [usize; 2],
        owner: Option<&str>,
    ) -> io::Result<Option<(usize, bool, &'static str)>> {
        let context = &self.context;
        let ctx = context.0.as_ptr();
        let generation = self
            .generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?;
        let Some(cache) = &mut generation.ram_cache else {
            return Ok(None);
        };
        cache.relieve_pressure();
        let Some(hit) = cache.best(&generation.tokens, prompt, cuts, owner) else {
            return Ok(None);
        };
        if let Some(shared) = &generation.shared_cache
            && shared
                .matching_position(&generation.tokens, prompt, cuts)
                .is_some_and(|position| position >= hit.position)
        {
            return Ok(None);
        }
        if generation.saved.is_some_and(|active| {
            active < prompt.len()
                && prompt.starts_with(&generation.tokens[..active])
                && (active > hit.position
                    || (active == hit.position
                        && (!hit.preferred || owner == cache.owner.as_deref())))
        }) {
            return Ok(None);
        }
        let restored = (|| {
            if let RamSource::Disk(entry, index) = hit.source {
                use std::io::Read;

                let Some(mut loaded) = cache.disk.as_mut().unwrap().read(entry, index)? else {
                    return Ok(None);
                };
                if loaded.point.adapt.is_some() != generation.adapt.is_some() {
                    return Ok(None);
                }
                if cache.disk_only()
                    && !generation.saved_boolean_prefix
                    && generation.saved == Some(generation.tokens.len())
                {
                    cache.persist_frontier(ctx, &generation.tokens, generation.adapt.as_ref())?;
                } else {
                    cache.park(ctx, &generation.tokens, loaded.point.state.capacity())?;
                }
                checkpoint(context, RESET, 0)?;
                cache
                    .staging
                    .stream_history(ctx, false, loaded.ids.len(), |bytes| {
                        loaded.file.read_exact(bytes)
                    })?;
                if let (Some(adapt), ExpertSource::Arena(arena), Some(saved)) = (
                    &mut generation.adapt,
                    &generation.experts,
                    loaded.point.adapt.as_ref(),
                ) {
                    adapt.load_cache_anchor(ctx, arena, saved, hit.position)?;
                }
                cache.staging.load(ctx, hit.position, &loaded.point.state)?;
                let canonical = loaded.point.kind.canonical();
                cache.live.clear();
                cache.set_owner(loaded.owner.as_deref());
                cache.retain_loaded(loaded.point);
                return Ok(Some((Some(loaded.ids), canonical, "disk")));
            }
            let (point, entry, source) = match hit.source {
                RamSource::Live(index) => (&cache.live[index], None, "ram-active"),
                RamSource::Stored(entry, index) => {
                    let entry = cache.stored.remove(entry).unwrap();
                    let reserved = entry.bytes();
                    cache.park(ctx, &generation.tokens, reserved)?;
                    checkpoint(context, RESET, 0)?;
                    cache
                        .staging
                        .load_history(ctx, entry.ids.len(), &entry.history)?;
                    cache.live = entry.points;
                    cache.owner = entry.owner;
                    (&cache.live[index], Some(entry.ids), "ram")
                }
                RamSource::Disk(..) => unreachable!(),
            };
            if entry.is_none() {
                checkpoint(context, RESET, 0)?;
            }
            if let (Some(adapt), ExpertSource::Arena(arena), Some(saved)) = (
                &mut generation.adapt,
                &generation.experts,
                point.adapt.as_ref(),
            ) {
                adapt.load_cache_anchor(ctx, arena, saved, hit.position)?;
            }
            cache.staging.load(ctx, hit.position, &point.state)?;
            Ok::<_, io::Error>(Some((entry, point.kind.canonical(), source)))
        })();
        match restored {
            Ok(Some((tokens, canonical, source))) => {
                if let Some(tokens) = tokens {
                    if let Some(shared) = &mut generation.shared_cache {
                        // E2 points refer to the KV still resident in this
                        // session. After a history import those IDs no longer
                        // describe the state saved in the E2 points.
                        shared.truncate(0);
                    }
                    generation.tokens = tokens;
                }
                generation.tokens.truncate(hit.position);
                cache.truncate(hit.position);
                generation.saved = Some(hit.position);
                generation.saved_boolean_prefix = false;
                generation.clear_prefill_replay();
                Ok(Some((hit.position, canonical, source)))
            }
            Ok(None) => Ok(None),
            Err(error) => {
                self.reset()?;
                Err(error)
            }
        }
    }

    pub(crate) fn chat_prefix_cuts(&self, boundaries: [usize; 2]) -> [usize; 2] {
        if self.generation.as_ref().is_some_and(|generation| {
            generation.shared_cache.is_some() || generation.ram_cache.is_some()
        }) {
            prompt_cache::cuts(boundaries)
        } else {
            [0; 2]
        }
    }

    pub(crate) fn restore_shared_prefix(
        &mut self,
        prompt: &[u32],
        cuts: [usize; 2],
    ) -> io::Result<Option<usize>> {
        let generation = self.generation()?;
        if !generation.shared_cache.as_ref().is_some_and(|cache| {
            cache
                .matching_position(&generation.tokens, prompt, cuts)
                .is_some()
        }) {
            return Ok(None);
        }
        self.park_ram_prompt()?;
        let ctx = self.context.0.as_ptr();
        let context = &self.context;
        let generation = self
            .generation
            .as_mut()
            .ok_or_else(|| io::Error::other("token I/O is not initialized"))?;
        let Some(cache) = &mut generation.shared_cache else {
            return Ok(None);
        };
        let restored = cache.load(ctx, &generation.tokens, prompt, cuts, |counts, position| {
            if let (Some(adapt), ExpertSource::Arena(arena)) =
                (&mut generation.adapt, &generation.experts)
            {
                // Shared points come from cold prefills on static or exact
                // fitted placement. Resume with the same base slots and
                // counters without charging prefix demand to decode.
                checkpoint(context, RESET, 0)?;
                adapt.reset(ctx)?;
                adapt.begin_prefill(ctx, position)?;
                set_counts(ctx, counts)?;
                adapt.save(ctx)?;
                adapt.restore(ctx, arena, position)?;
            }
            Ok(())
        });
        let position = match restored {
            Ok(Some(position)) => position,
            Ok(None) => return Ok(None),
            Err(error) => {
                self.reset()?;
                return Err(error);
            }
        };
        cache.truncate(position);
        generation.tokens.truncate(position);
        generation.saved = Some(position);
        generation.saved_boolean_prefix = false;
        generation.clear_prefill_replay();
        Ok(Some(position))
    }

    pub(crate) fn reset(&mut self) -> io::Result<()> {
        let allocation_error = rewind(&self.context, RESET, 0)?;
        let context = self.context.0.as_ptr();
        let generation = self.generation()?;
        if let Some(adapt) = &mut generation.adapt {
            adapt.reset(context)?;
        }
        generation.saved = None;
        generation.saved_boolean_prefix = false;
        generation.tokens.clear();
        if let Some(cache) = &mut generation.shared_cache {
            cache.truncate(0);
        }
        if let Some(cache) = &mut generation.ram_cache {
            cache.truncate(0);
            cache.owner = None;
        }
        generation.clear_prefill_replay();
        generation.synthetic = false;
        generation.misses = 0;
        allocation_error.map_or(Ok(()), Err)
    }

    #[cfg(test)]
    pub(super) fn simulate_cpu_stall(&mut self) {
        self.set_cpu_test_mode(1);
    }

    #[cfg(test)]
    pub(super) fn set_cpu_test_mode(&mut self, kind: u32) {
        self.generation()
            .unwrap()
            .pool
            .as_ref()
            .unwrap()
            .set_cpu_test_mode(kind);
    }

    #[cfg(test)]
    pub(super) fn replace_doorbells(&mut self, detach: bool) -> io::Result<()> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        let next = MappedJob::allocate()?;
        assert_ne!(next.pointer(), generation.mapped.pointer());
        let old_pool = generation.pool.take().unwrap();
        old_pool.idle();
        drop(old_pool);
        if detach {
            status(
                unsafe { ffi::qw_set_doorbells(ctx, ptr::null_mut(), 0) },
                "detach captured doorbells",
            )?;
        }
        status(
            unsafe { ffi::qw_set_doorbells(ctx, next.pointer(), size_of::<QvJob>()) },
            "reattach doorbells",
        )?;
        // Release the old mapping before the next launch. A stale exec must
        // never be able to submit a job to this address again.
        generation.mapped = next;
        generation.pool = Some(CpuPool::start_with_source(
            Arc::clone(&generation.mapped),
            generation.experts.clone(),
        )?);
        generation
            .pool
            .as_ref()
            .unwrap()
            .row_mode(generation.row_mode)?;
        Ok(())
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn adaptive_cache_publish_fenced() {
    use crate::bench_fixture::Fixture;
    use crate::runtime::placement::pool;

    let model = Arc::new(
        Model::open(
            super::test_ops::env_path("QWEN_SHARD1"),
            super::test_ops::env_path("QWEN_SHARD2"),
        )
        .unwrap(),
    );
    let weights = unsafe { model.map_weights().unwrap() };
    let profile = Placement::profile(None).unwrap();
    let mut session =
        Session::load_selected(Arc::clone(&model), &weights, 4096, false, &profile, true).unwrap();
    let context = session.context.0.as_ptr();
    let mut receipt = ptr::null();
    assert_eq!(
        unsafe { ffi::qw_set_route_capture(context, 1, &mut receipt) },
        0
    );
    assert!(!receipt.is_null());
    let fixture = Fixture::read(Path::new("tests/fixtures/fixture_4k.json")).unwrap();
    session.ingest(fixture.prompt_ids[0]).unwrap();
    session.save_checkpoint().unwrap();
    let expected = session.step_logits(fixture.prompt_ids[1]).unwrap().to_vec();
    assert!(expected.iter().all(|value| value.is_finite()));
    let expected_misses = session.last_misses();
    let routes = unsafe { receipt.cast::<[u8; ROUTE_BYTES]>().read_volatile() };
    session.restore_checkpoint().unwrap();

    let actual = profile.adaptive();
    let (layer, victim, expert) = actual
        .pairs
        .iter()
        .find_map(|&(layer, victim)| {
            if actual.spares[pool(layer)] == 0
                || !routes[layer * 8..(layer + 1) * 8].contains(&(victim as u8))
            {
                return None;
            }
            (0..256)
                .find(|&expert| !actual.pairs.contains(&(layer, expert)))
                .map(|expert| (layer, victim, expert))
        })
        .unwrap();
    let generation = session.generation.as_ref().unwrap();
    let ExpertSource::Arena(arena) = &generation.experts else {
        panic!("missing expert arena")
    };
    let swap = |expert: usize, victim: usize| {
        let [gate, up, down] = arena
            .planes(layer, expert)
            .map(|plane| plane.as_ptr().cast());
        ffi::ExpertSwap {
            layer: layer as i32,
            expert: expert as i32,
            victim: victim as i32,
            new_slot: -1,
            old_slot: -1,
            gate,
            up,
            down,
        }
    };
    let epoch = session.budget().unwrap().slot_generation;
    let mut first = swap(expert, victim);
    let mut second = swap(victim, expert);
    let mut duplicates = [swap(expert, victim), swap(expert, victim)];
    assert_eq!(unsafe { ffi::qw_adapt_swap(context, &mut first, 1, 2) }, 0);
    assert_eq!(unsafe { ffi::qw_adapt_advance(context, 0) }, 0);
    assert_eq!(session.budget().unwrap().slot_generation, epoch);
    assert_eq!(unsafe { ffi::qw_adapt_cancel(context) }, 0);
    assert_eq!(unsafe { ffi::qw_adapt_swap(context, &mut first, 1, 1) }, 0);
    assert_eq!(unsafe { ffi::qw_adapt_advance(context, 0) }, 0);
    assert_eq!(session.budget().unwrap().slot_generation, 1 - epoch);
    second.new_slot = first.old_slot;
    assert_eq!(unsafe { ffi::qw_adapt_swap(context, &mut second, 1, 1) }, 0);
    assert_eq!(unsafe { ffi::qw_adapt_advance(context, 0) }, 0);
    assert_eq!(
        unsafe { ffi::qw_adapt_swap(context, duplicates.as_mut_ptr(), 2, 1) },
        1
    );
    assert_eq!(session.budget().unwrap().slot_generation, epoch);
    let logits = session.step_logits(fixture.prompt_ids[1]).unwrap();
    assert!(
        logits
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(session.last_misses(), expected_misses);
    assert_eq!(session.position(), 2);
    println!(
        "adaptive generations {epoch}→{}→{epoch}, invalid duplicate unchanged, identical logits and misses",
        1 - epoch
    );
}

#[cfg(test)]
include!("tests/suffix.rs");

#[cfg(test)]
include!("tests/warm_prefill.rs");

#[cfg(test)]
include!("tests/tool_replay.rs");

#[cfg(test)]
include!("tests/cancel_replay.rs");
