use super::Session;
use crate::{bench_fixture::Fixture, embedding::VOCAB};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io,
    ops::Range,
    path::Path,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Instant,
};

const COLD_TOKENS: [usize; 10] = [3584, 4096, 97, 2048, 511, 64, 1792, 95, 3072, 1024];
const DECODE_PER_TURN: usize = 125;
const TURNS: usize = 4;
const LIMIT: u64 = 16 * 1024 * 1024;
const AGENT_PREFIX: usize = 3500;

pub(super) fn run(
    session: &mut Session<'_>,
    fixture: &Fixture,
    corpus: &[Vec<u32>],
    directory: &Path,
) -> io::Result<Value> {
    fs::create_dir_all(directory)?;
    if !session.uses_prefill_jobs(4096) {
        return Err(io::Error::other("soak requires batched server prefill"));
    }
    let mut observed = vec![0.; VOCAB];
    let mut reference = vec![0.; VOCAB];
    session.with_active_workers(|session| {
        let warm = session.with_prefill_routes(|session| {
            session.prefill_chunk(&corpus[0], false, |_, _| Ok(()))
        })?;
        agent_sequence(session, &corpus[0], warm, &fixture.warm_suffix_ids)
    })?;
    let (timeouts, cpu_failures) = session.recovery_attempts()?;
    if timeouts != 0 || cpu_failures != 0 {
        return Err(io::Error::other(format!(
            "soak warmup required token recovery: timeouts={timeouts} cpu_failures={cpu_failures}"
        )));
    }
    session.reset()?;
    let (rss_start, private_start) = process_memory()?;
    let vram_start = session.budget()?.vram_free_bytes;
    eprintln!(
        "bench soak start rss_bytes={rss_start} private_bytes={private_start} vram_free_bytes={vram_start}"
    );
    let started = Instant::now();
    let mut cycles = |range: Range<usize>| {
        for index in range {
            let source = if index % 5 == 0 {
                &fixture.prompt_ids
            } else {
                &corpus[(index - 1) % corpus.len()]
            };
            let size = COLD_TOKENS[(index + index / 10) % COLD_TOKENS.len()].min(source.len());
            let ids = &source[..size];
            let result = session.with_active_workers(|session| {
                let first = cold(session, ids, &mut observed)?;
                if (index + 1) % 10 == 0 {
                    let want = cold(session, ids, &mut reference)?;
                    let same = observed
                        .iter()
                        .zip(reference.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    if first != want || !same {
                        return Err(io::Error::other("soak Tier A replay differed"));
                    }
                }
                agent_sequence(session, ids, first, &fixture.warm_suffix_ids)
            });
            result
                .map_err(|error| io::Error::other(format!("soak cycle {}: {error}", index + 1)))?;
            let (timeouts, cpu_failures) = session.recovery_attempts()?;
            if timeouts != 0 || cpu_failures != 0 {
                return Err(io::Error::other(format!(
                    "soak cycle {} required token recovery: timeouts={timeouts} cpu_failures={cpu_failures}",
                    index + 1
                )));
            }
            eprintln!(
                "bench soak cycle={} cold_tokens={} committed_decode={}",
                index + 1,
                ids.len(),
                (index + 1) * TURNS * DECODE_PER_TURN
            );
            if (index + 1) % 10 == 0 {
                let (rss, private) = process_memory()?;
                eprintln!(
                    "bench soak cycle={} rss_bytes={rss} private_bytes={private} vram_free_bytes={}",
                    index + 1,
                    session.budget()?.vram_free_bytes
                );
            }
        }
        Ok(())
    };
    cycles(0..33)?;
    let loaded = Instant::now();
    let builds = with_build_load(directory, || cycles(33..66))?;
    let build_phase_s = loaded.elapsed().as_secs_f64();
    cycles(66..100)?;
    session.reset()?;
    let (rss_end, private_end) = process_memory()?;
    let vram_end = session.budget()?.vram_free_bytes;
    let (timeouts, cpu_failures) = session.recovery_attempts()?;
    Ok(json!({
        "engine":"qwenstein", "mode":"soak", "elapsed_s":started.elapsed().as_secs_f64(),
        "cold_requests":100, "tier_a_checks":10, "decode_tokens":100*TURNS*DECODE_PER_TURN,
        "token_timeouts":timeouts, "cpu_failures":cpu_failures,
        "restore_checks":100*(TURNS-1), "build_cycles":33, "builds_completed":builds,
        "build_phase_s":build_phase_s, "rss_start_bytes":rss_start, "rss_end_bytes":rss_end,
        "private_start_bytes":private_start, "private_end_bytes":private_end,
        "vram_start_bytes":vram_start, "vram_end_bytes":vram_end,
        "rss_delta_bytes":rss_end as i64 - rss_start as i64,
        "private_delta_bytes":private_end as i64 - private_start as i64,
        "vram_delta_bytes":vram_end as i64 - vram_start as i64,
        "memory_pass":memory_pass(private_start, private_end, vram_start, vram_end),
    }))
}

fn memory_pass(private_start: u64, private_end: u64, vram_start: u64, vram_end: u64) -> bool {
    private_end.saturating_sub(private_start) <= LIMIT
        && vram_start.saturating_sub(vram_end) <= LIMIT
}

fn cold(session: &mut Session<'_>, ids: &[u32], logits: &mut [f32]) -> io::Result<u32> {
    session.reset()?;
    session.with_prefill_routes(|session| {
        session.prefill_chunk(ids, false, |_, row| {
            if row.len() != logits.len() {
                return Err(io::Error::other("soak received an incomplete logit row"));
            }
            logits.copy_from_slice(row);
            Ok(())
        })
    })
}

fn agent_sequence(
    session: &mut Session<'_>,
    ids: &[u32],
    mut next: u32,
    suffix: &[u32],
) -> io::Result<()> {
    if ids.len() > AGENT_PREFIX {
        session.reset()?;
        next = session.prefill_prompt(&ids[..AGENT_PREFIX], || Ok(()))?;
    }
    let base = session.position();
    for turn in 0..TURNS {
        for _ in 0..DECODE_PER_TURN {
            next = session.step_greedy(next)?;
        }
        if turn + 1 < TURNS {
            let frontier = session.position();
            session.save_checkpoint()?;
            let discarded = session.step_greedy(next)?;
            session.restore_checkpoint()?;
            if session.position() != frontier || session.step_greedy(next)? != discarded {
                return Err(io::Error::other("soak checkpoint replay differed"));
            }
            session.restore_checkpoint()?;
            next = session.prefill_prompt(suffix, || Ok(()))?;
        }
    }
    let expected = base + TURNS * DECODE_PER_TURN + (TURNS - 1) * suffix.len();
    if session.position() != expected {
        return Err(io::Error::other("soak committed position differed"));
    }
    Ok(())
}

fn with_build_load(directory: &Path, run: impl FnOnce() -> io::Result<()>) -> io::Result<usize> {
    thread::scope(|scope| {
        let (cancel, stop) = mpsc::channel::<()>();
        let (started, ready) = mpsc::sync_channel(1);
        let build = scope.spawn(move || {
            let mut count = 0;
            loop {
                let output = File::create(directory.join(format!("load-{count:03}.log")))?;
                let mut child = Command::new("cargo")
                    .args([
                        "build",
                        "--release",
                        "--offline",
                        "--locked",
                        "--features",
                        "runtime",
                        "--target-dir",
                    ])
                    .arg(directory.join(format!("load-{count:03}")))
                    .stdin(Stdio::null())
                    .stdout(output.try_clone()?)
                    .stderr(output)
                    .spawn()?;
                if count == 0 {
                    let _ = started.send(());
                }
                let status = child.wait()?;
                if !status.success() {
                    return Err(io::Error::other(format!(
                        "soak background build {count} exited {status}"
                    )));
                }
                count += 1;
                if !matches!(stop.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                    return Ok(count);
                }
            }
        });
        let result = ready.recv().ok().map(|()| run());
        drop(cancel);
        let count = build
            .join()
            .map_err(|_| io::Error::other("soak build worker panicked"))??;
        result.ok_or_else(|| io::Error::other("soak background build never started"))??;
        Ok(count)
    })
}

#[cfg(windows)]
fn process_memory() -> io::Result<(u64, u64)> {
    use std::{ffi::c_void, mem::size_of};
    #[repr(C)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        other: [usize; 6],
        private_usage: usize,
    }
    const _: () =
        assert!(std::mem::offset_of!(Counters, private_usage) == 8 + 8 * size_of::<usize>());
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, cb: u32) -> i32;
    }
    let cb = size_of::<Counters>() as u32;
    let mut counters = Counters {
        cb,
        page_faults: 0,
        peak_working_set: 0,
        working_set: 0,
        other: [0; 6],
        private_usage: 0,
    };
    // The pseudo-handle refers only to this process. The API writes one Counters value.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, cb) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((counters.working_set as u64, counters.private_usage as u64))
}

#[cfg(not(windows))]
fn process_memory() -> io::Result<(u64, u64)> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "soak process memory counters require Windows",
    ))
}

#[cfg(test)]
#[test]
fn soak_memory_limits_private_growth_and_vram_loss() {
    assert!(memory_pass(2 * LIMIT, 0, LIMIT, 3 * LIMIT));
    assert!(memory_pass(LIMIT, 2 * LIMIT, 2 * LIMIT, LIMIT));
    assert!(!memory_pass(LIMIT, 2 * LIMIT + 1, LIMIT, LIMIT));
    assert!(!memory_pass(LIMIT, LIMIT, 2 * LIMIT + 1, LIMIT));
}

#[cfg(all(test, windows))]
#[test]
fn soak_reads_private_commit_from_the_current_process() {
    let (working_set, private_usage) = process_memory().unwrap();
    assert!(working_set > 0 && private_usage > 0);
}
