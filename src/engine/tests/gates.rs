//! Real-model checks for the two shipping server loaders.

use super::Session;
use crate::{embedding::VOCAB, gguf::Model, protocol::Tokenizer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, io, path::PathBuf, sync::Arc, time::Instant};

fn path(name: &str) -> PathBuf {
    std::env::var_os(name).expect(name).into()
}

pub(super) fn read(name: &str) -> io::Result<Value> {
    Ok(serde_json::from_reader(File::open(path(name))?)?)
}

fn hash(row: &[f32]) -> String {
    assert_eq!(row.len(), VOCAB);
    let mut digest = Sha256::new();
    for &logit in row {
        assert!(logit.is_finite());
        digest.update(logit.to_bits().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

pub(super) fn greedy_hash(row: &[f32]) -> (u32, String) {
    (
        crate::chat_http::greedy(row).expect("finite logits"),
        hash(row),
    )
}

pub(super) fn with_session<T>(
    check: impl FnOnce(&mut Session<'_>, &Tokenizer, u32) -> io::Result<T>,
) -> io::Result<T> {
    if let Some(admit) = std::env::var_os("QWEN_ADMIT") {
        let admit = PathBuf::from(admit);
        let clock = Instant::now();
        while !admit.is_file() {
            if clock.elapsed().as_secs() >= 30 {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "waiting for runtime binding",
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
    let capacity = std::env::var("QWEN_CAPACITY").unwrap().parse().unwrap();
    let fitted = match std::env::var("QWEN_ARM").as_deref() {
        Ok("A") => false,
        Ok("B") => true,
        _ => panic!("set QWEN_ARM=A or B"),
    };
    assert!(!std::env::vars_os().any(|(key, value)| {
        key.to_string_lossy().starts_with("QWENSTEIN_ENGINE_")
            && !(key == "QWENSTEIN_ENGINE_BARE_BOOLEAN" && value == "0")
    }));
    let mut model = Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?;
    let tokenizer = Tokenizer::from_model(&mut model)?;
    let model = Arc::new(model);
    let weights = unsafe { model.map_weights()? };
    let mut session = if fitted {
        Session::load_exact_fitted_server(Arc::clone(&model), &weights, capacity)?
    } else {
        Session::load_server(Arc::clone(&model), &weights, capacity, false, None, false)?
    };
    let budget = session.budget()?;
    assert_eq!(session.fitted_reserve(), fitted.then_some([8, 16, 8]));
    assert!(budget.vram_free_bytes >= 700 * (1 << 20));
    println!(
        "gate_session {}",
        json!({
            "capacity": capacity, "fitted": fitted, "hc0": false,
            "slots": budget.slots_per_pool, "reserve": session.fitted_reserve(),
            "arena_bytes": budget.arena_bytes, "expert_budget_bytes": budget.expert_budget_bytes,
            "geometry": session.geometry_receipt(),
            "vram_free_bytes": budget.vram_free_bytes
        })
    );
    let value = session.with_active_workers(|session| check(session, &tokenizer, capacity))?;
    let activity = if fitted {
        session.fitted_activity()?
    } else {
        (0, 0)
    };
    println!(
        "gate_activity {}",
        json!({"swaps": activity.0, "mapped_ranks": activity.1})
    );
    assert_eq!(session.recovery_attempts()?, (0, 0));
    Ok(value)
}

#[test]
#[ignore = "requires both pinned GGUF shards, a frozen tape and exclusive Ada GPU"]
fn gate_fixed() -> io::Result<()> {
    let tape = read("QWEN_TAPE")?;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let targets: Vec<u32> = serde_json::from_value(tape["targets"].clone())?;
    assert_eq!(targets.len(), 2048);
    with_session(|session, _, capacity| {
        assert_eq!(tape["capacity"], capacity);
        assert_eq!(cold.len(), capacity as usize - 4096);
        let clock = Instant::now();
        let first = session.prefill_prompt(&cold, || Ok(()))?;
        let prefill_s = clock.elapsed().as_secs_f64();
        let mut predictions = Vec::with_capacity(targets.len());
        let clock = Instant::now();
        for &id in &targets {
            predictions.push(session.step_greedy(id)?);
        }
        let decode_s = clock.elapsed().as_secs_f64();
        let mut logits = Vec::new();
        for &id in &targets[..16] {
            logits.push(greedy_hash(session.step_logits(id)?));
        }
        let position = cold.len() + targets.len() + logits.len();
        assert_eq!(session.position(), position);
        let warm = |session: &mut Session<'_>| -> io::Result<_> {
            let id = session.prefill_prompt_with_reuse(&targets[..103], true, || Ok(()))?;
            let row = greedy_hash(session.step_logits(id)?);
            assert_eq!(session.position(), position + 104);
            Ok((id, row))
        };
        session.save_checkpoint()?;
        let expected = warm(session)?;
        session.restore_checkpoint()?;
        assert_eq!(session.position(), position);
        let cancelled = session.prefill_prompt_with_reuse(&targets[..103], true, || {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "cancel warm prefill",
            ))
        });
        assert_eq!(cancelled.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert_eq!(session.position(), position);
        assert_eq!(warm(session)?, expected);
        println!(
            "gate_fixed {}",
            json!({"first": first, "prefill_s": prefill_s, "decode_s": decode_s,
                   "predictions": predictions, "logits": logits, "warm": expected,
                   "cursor": session.position()})
        );
        Ok(())
    })
}

#[cfg(windows)]
fn private_bytes() -> io::Result<u64> {
    let command = format!(
        "(Get-Process -Id {}).PrivateMemorySize64",
        std::process::id()
    );
    let output = std::process::Command::new("pwsh")
        .args(["-NoProfile", "-NonInteractive", "-Command", &command])
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other("could not sample private memory"));
    }
    String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .map_err(io::Error::other)
}

#[cfg(windows)]
fn with_build_load(run: impl FnOnce() -> io::Result<()>) -> io::Result<usize> {
    use std::{process::Command, sync::mpsc};
    let folder = path("QWEN_BUILD_LOAD");
    let tool = path("QWEN_BUILD_WRAPPER");
    let exe = std::env::current_exe()?;
    let libraries = exe.parent().expect("test executable directory");
    std::fs::create_dir(&folder)?;
    std::thread::scope(|scope| {
        let (cancel, stop) = mpsc::channel::<()>();
        let (started, ready) = mpsc::sync_channel(1);
        let worker = scope.spawn(move || -> io::Result<usize> {
            for count in 0.. {
                let target = folder.join(format!("load-{count}"));
                let log = File::create(target.with_extension("log"))?;
                let mut child = Command::new("cmd")
                    .args(["/d", "/c"])
                    .arg(&tool)
                    .args([
                        "cargo",
                        "build",
                        "--bin",
                        "qwenstein",
                        "--release",
                        "--offline",
                        "--locked",
                        "--features",
                        "runtime",
                        "--target-dir",
                    ])
                    .arg(target)
                    .env("QWENSTEIN_ENGINE_LIB_DIR", libraries)
                    .env("QWENSTEIN_GGML_LIB_DIR", libraries)
                    .stdout(log.try_clone()?)
                    .stderr(log)
                    .spawn()?;
                if count == 0 {
                    let _ = started.send(());
                }
                if !child.wait()?.success() {
                    return Err(io::Error::other("R1′-lite background build failed"));
                }
                if !matches!(stop.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                    return Ok(count + 1);
                }
            }
            unreachable!()
        });
        let result = ready.recv().ok().map(|()| run());
        drop(cancel);
        let completed = worker
            .join()
            .map_err(|_| io::Error::other("build worker panicked"))??;
        result.ok_or_else(|| io::Error::other("background build never started"))??;
        Ok(completed)
    })
}

#[cfg(windows)]
#[test]
#[ignore = "requires original GGUF, exclusive Ada GPU and the pinned Rust build environment"]
fn gate_soak() -> io::Result<()> {
    use crate::bench_fixture::Fixture;
    let fixture = Fixture::read(&path("QWEN_SOAK_FIXTURE"))?;
    let corpus = read("QWEN_QUICK")?;
    let mut sequences = vec![];
    for group in corpus["sets"].as_object().unwrap().values() {
        for row in group.as_array().unwrap() {
            sequences.push(serde_json::from_value::<Vec<u32>>(row.clone())?);
        }
    }
    with_session(|session, _, capacity| {
        assert_eq!(std::env::var("QWEN_ARM").as_deref(), Ok("B"));
        let requests = match capacity {
            131_072 => 40,
            262_144 if std::env::var_os("QWEN_SOAK").is_some() => 10,
            262_144 => 20,
            _ => panic!("unknown soak capacity"),
        };
        let cold_sizes = [3584, 4096, 97, 2048, 511, 64, 1792, 95, 3072, 1024];
        let cold = |session: &mut Session<'_>, ids: &[u32]| -> io::Result<_> {
            session.reset()?;
            let mut logits = None;
            let id = session.with_prefill_routes(|s| {
                s.prefill_chunk(ids, false, |_, row| {
                    logits = Some(hash(row));
                    Ok(())
                })
            })?;
            Ok((id, logits.expect("final prefill logits")))
        };
        let episode = |session: &mut Session<'_>, ids: &[u32], mut id: u32| -> io::Result<()> {
            if ids.len() > 3500 {
                session.reset()?;
                id = session.prefill_prompt(&ids[..3500], || Ok(()))?;
            }
            let base = session.position();
            for turn in 0..4 {
                for _ in 0..125 {
                    id = session.step_greedy(id)?;
                }
                if turn < 3 {
                    let frontier = session.position();
                    session.save_checkpoint()?;
                    let expected = greedy_hash(session.step_logits(id)?);
                    session.restore_checkpoint()?;
                    assert_eq!(session.position(), frontier);
                    assert_eq!(greedy_hash(session.step_logits(id)?), expected);
                    session.restore_checkpoint()?;
                    id = session.prefill_prompt_with_reuse(
                        &fixture.warm_suffix_ids,
                        true,
                        || Ok(()),
                    )?;
                }
            }
            assert_eq!(
                session.position(),
                base + 500 + 3 * fixture.warm_suffix_ids.len()
            );
            Ok(())
        };
        let ids = &fixture.prompt_ids[..3500.min(fixture.prompt_ids.len())];
        let (first, _) = cold(session, ids)?;
        episode(session, ids, first)?;
        session.reset()?;
        let before = (private_bytes()?, session.budget()?.vram_free_bytes);
        let mut cycles = |range: std::ops::Range<usize>| -> io::Result<()> {
            for i in range {
                let source = if i % 5 == 0 {
                    &fixture.prompt_ids
                } else {
                    &sequences[i % sequences.len()]
                };
                let ids = &source[..cold_sizes[i % cold_sizes.len()].min(source.len())];
                let (id, digest) = cold(session, ids)?;
                if (i + 1) % 10 == 0 {
                    assert_eq!(cold(session, ids)?, (id, digest));
                }
                episode(session, ids, id)?;
                assert_eq!(session.recovery_attempts()?, (0, 0));
                println!("gate_soak_cycle {}", i + 1);
            }
            Ok(())
        };
        let one_third = requests / 3;
        cycles(0..one_third)?;
        let builds = with_build_load(|| cycles(one_third..2 * one_third))?;
        cycles(2 * one_third..requests)?;
        session.reset()?;
        let after = (private_bytes()?, session.budget()?.vram_free_bytes);
        let pass = after.0.saturating_sub(before.0) <= 16 * (1 << 20)
            && before.1.saturating_sub(after.1) <= 16 * (1 << 20);
        println!(
            "gate_soak {}",
            json!({"cold": requests, "steps": requests * 500, "restore_checks": requests * 3,
                   "tier_a": requests / 10, "builds": builds, "before": before, "after": after,
                   "memory_pass": pass})
        );
        assert!(pass);
        Ok(())
    })
}
