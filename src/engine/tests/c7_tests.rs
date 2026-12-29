use super::{
    test_ops::{dot, env_path, op, tensor},
    *,
};
use crate::{
    bench_fixture::Fixture,
    chat_http::greedy,
    embedding::VOCAB,
    gguf::{GgmlType, Model},
    quant::RowKernel,
};
use std::{path::Path, sync::Arc, time::Instant};

fn open_model() -> Arc<Model> {
    Arc::new(Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap())
}

fn fixture() -> Fixture {
    Fixture::read(Path::new("tests/fixtures/fixture_4k.json")).unwrap()
}

fn native_state(session: &Session<'_>) -> io::Result<(Vec<i32>, [u32; 6])> {
    let mut slots = vec![0; 40 * crate::runtime::plan::EXPERTS];
    let mut state = [0; 6];
    status(
        unsafe {
            ffi::qw_slot_witness(
                session.context.0.as_ptr(),
                slots.as_mut_ptr(),
                slots.len(),
                state.as_mut_ptr(),
            )
        },
        "read published slot owners and bank",
    )?;
    Ok((slots, state))
}

#[test]
#[ignore = "requires the pinned long tapes, original GGUF shards and exclusive Ada GPU"]
fn fitted_tape() -> io::Result<()> {
    use super::gates::{greedy_hash, read, with_session};
    use serde_json::json;
    use sha2::{Digest, Sha256};

    assert_eq!(std::env::var("QWEN_ARM").as_deref(), Ok("B"));
    let tape = read("QWEN_TAPE")?;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let targets: Vec<u32> = serde_json::from_value(tape["targets"].clone())?;
    assert_eq!(targets.len(), 2048);
    let suffixes = match std::env::var("QWEN_SUFFIX_ORDER").as_deref() {
        Ok("524,103") => [524, 103],
        Ok("103,524") => [103, 524],
        _ => panic!("set QWEN_SUFFIX_ORDER"),
    };
    with_session(|session, _, capacity| {
        assert_eq!(tape["capacity"], capacity);
        assert!(matches!(capacity, 131_072 | 262_144));
        assert_eq!(cold.len(), capacity as usize - 4096);
        session.observe_warm();
        let began = Instant::now();
        let first = session.prefill_prompt(&cold, || Ok(()))?;
        let cold_s = began.elapsed().as_secs_f64();
        let mut predictions = Vec::with_capacity(targets.len());
        let began = Instant::now();
        for &token in &targets {
            predictions.push(session.step_greedy(token)?);
        }
        let decode_s = began.elapsed().as_secs_f64();
        let mut vectors = Vec::with_capacity(16);
        for &token in &targets[..16] {
            vectors.push(greedy_hash(session.step_logits(token)?));
        }

        let checkpoint_hash = |session: &Session<'_>| -> io::Result<String> {
            let (slots, native) = native_state(session)?;
            let state = json!({
                "position": session.position(),
                "journal": session.adapt_journal(),
                "native": native,
                "slots": slots,
                "counts": crate::runtime::adapt::snapshot_counts(session.context.0.as_ptr())?,
            });
            Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(&state)?)))
        };
        let base = cold.len() + targets.len() + 16;
        assert_eq!(session.position(), base);
        let activity = session.fitted_activity()?;
        assert!(activity.0 > 0);
        session.save_checkpoint()?;
        let checkpoint = checkpoint_hash(session)?;
        let mut warm = serde_json::Map::new();
        for count in suffixes {
            let suffix = &targets[..count];
            let began = Instant::now();
            session.restore_checkpoint()?;
            let restore_s = began.elapsed().as_secs_f64();
            assert_eq!(checkpoint_hash(session)?, checkpoint);
            let began = Instant::now();
            let id = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
            let prefill_s = began.elapsed().as_secs_f64();
            let started_decode = Instant::now();
            let mut continuation = Vec::with_capacity(256);
            let next_tokens = &targets[count..count + 256];
            for &token in &next_tokens[..32] {
                continuation.push(session.step_greedy(token)?);
            }
            let decode32_s = started_decode.elapsed().as_secs_f64();
            for &token in &next_tokens[32..] {
                continuation.push(session.step_greedy(token)?);
            }
            let decode_s = started_decode.elapsed().as_secs_f64();
            assert_eq!(session.position(), base + count + 256);

            session.restore_checkpoint()?;
            assert_eq!(checkpoint_hash(session)?, checkpoint);
            let error = session
                .prefill_prompt_with_reuse(suffix, true, || {
                    Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "cancel warm suffix",
                    ))
                })
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::Interrupted);
            assert_eq!(checkpoint_hash(session)?, checkpoint);
            assert_eq!(
                session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?,
                id
            );
            let mut hashes = Vec::with_capacity(16);
            for (index, &token) in targets[count..count + 256].iter().enumerate() {
                let next = if index < 16 {
                    let hash = greedy_hash(session.step_logits(token)?);
                    let next = hash.0;
                    hashes.push(hash);
                    next
                } else {
                    session.step_greedy(token)?
                };
                assert_eq!(next, continuation[index], "warm {count}, step {index}");
            }
            warm.insert(count.to_string(), json!({
                "first": id, "restore_s": restore_s, "prefill_s": prefill_s, "decode_s": decode_s,
                "decode32_s": decode32_s, "continuation": continuation,
                "logits": hashes, "state": checkpoint_hash(session)?,
                "cancelled": true,
            }));
        }
        println!(
            "gate_warm {}",
            json!({"first": first, "cold_s": cold_s, "decode_s": decode_s, "predictions": predictions,
                   "logits": vectors, "state": checkpoint, "warm": warm, "activity": activity})
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires original GGUF shards and exclusive Ada GPU"]
fn fitted_warm_boundaries() -> io::Result<()> {
    use super::gates::{greedy_hash, with_session};
    use serde_json::json;

    assert_eq!(std::env::var("QWEN_ARM").as_deref(), Ok("B"));
    with_session(|session, _, capacity| {
        assert_eq!(capacity, 4096);
        session.observe_warm();
        let ids = fixture().prompt_ids;
        session.prefill_prompt(&ids[..1536], || Ok(()))?;
        for &id in &ids[1536..2048] {
            session.step_greedy(id)?;
        }
        assert!(session.fitted_activity()?.0 > 0);
        session.save_checkpoint()?;
        let initial = session.adapt_journal();
        for rows in [63, 64, 1024, 1025] {
            let suffix = &ids[2048..2048 + rows];
            session.restore_checkpoint()?;
            let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
            let expected = greedy_hash(session.step_logits(first)?);
            session.restore_checkpoint()?;
            let cancelled = session
                .prefill_prompt_with_reuse(suffix, true, || {
                    Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "cancel warm boundary",
                    ))
                })
                .unwrap_err();
            assert_eq!(cancelled.kind(), io::ErrorKind::Interrupted);
            assert_eq!(session.position(), 2048);
            assert_eq!(session.adapt_journal(), initial);
            assert_eq!(
                session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?,
                first
            );
            assert_eq!(greedy_hash(session.step_logits(first)?), expected);
            println!(
                "warm boundary {}",
                json!({"rows": rows, "first": first, "next": expected, "cursor": session.position()})
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires W enabled, original GGUF shards and exclusive Ada GPU"]
fn fitted_warm_faults() -> io::Result<()> {
    use super::gates::greedy_hash;

    assert_eq!(std::env::var("QWEN_ON_DEMAND").as_deref(), Ok("1"));
    let model = open_model();
    let weights = unsafe { model.map_weights()? };
    let mut session = Session::load_exact_fitted_server(Arc::clone(&model), &weights, 4096)?;
    let ids = fixture().prompt_ids;
    let suffix = &ids[2048..2151];
    let state = |session: &Session<'_>| -> io::Result<_> {
        Ok((
            session.adapt_journal(),
            native_state(session)?,
            crate::runtime::adapt::snapshot_counts(session.context.0.as_ptr())?,
        ))
    };
    let continuation = |session: &mut Session<'_>, first| -> io::Result<_> {
        let logits = greedy_hash(session.step_logits(first)?);
        let mut next = Vec::with_capacity(32);
        for &id in &ids[2151..2183] {
            next.push(session.step_greedy(id)?);
        }
        Ok((first, logits, next))
    };
    session.with_active_workers(|session| {
        session.prefill_prompt(&ids[..1536], || Ok(()))?;
        for &id in &ids[1536..2048] {
            session.step_greedy(id)?;
        }
        assert!(session.fitted_activity()?.0 > 0);
        session.save_checkpoint()?;
        let saved = state(session)?;
        let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
        let mut weights = [-1; 6];
        status(
            unsafe { ffi::qw_restored_weights(session.context.0.as_ptr(), weights.as_mut_ptr()) },
            "verify quantized weights of restored owners",
        )?;
        assert!(weights[0] >= 0 && weights[3] >= 0, "owners {weights:?}");
        let expected = continuation(session, first)?;

        for stage in [1, 2] {
            session.restore_checkpoint()?;
            status(
                unsafe { ffi::qw_abort_warm_once(session.context.0.as_ptr(), stage) },
                "inject warm copy cancellation",
            )?;
            let error = session
                .prefill_prompt_with_reuse(suffix, true, || Ok(()))
                .unwrap_err();
            assert!(error.to_string().contains("backend status 6"), "{error}");
            assert!(
                state(session)? == saved,
                "abort stage {stage} changed the checkpoint"
            );
            let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
            assert_eq!(continuation(session, first)?, expected);
            println!("warm abort stage={stage} exact retry");
        }

        session.restore_checkpoint()?;
        session.set_cpu_test_mode(5);
        let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
        assert_eq!(continuation(session, first)?, expected);
        println!("warm single timeout exact retry");

        for (mode, retry, code) in [(5, 5, 4), (8, 0, 8)] {
            session.restore_checkpoint()?;
            session.set_cpu_test_mode(mode);
            session.set_prefill_retry_test_mode(retry);
            let error = session
                .prefill_prompt_with_reuse(suffix, true, || Ok(()))
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("backend status {code}")),
                "{error}"
            );
            assert!(
                state(session)? == saved,
                "terminal CPU failure changed the checkpoint"
            );
            let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
            assert_eq!(continuation(session, first)?, expected);
            println!("warm CPU mode={mode} retry={retry} exact recovery");
        }

        session.restore_checkpoint()?;
        session.set_eager(true)?;
        let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
        assert_eq!(continuation(session, first)?, expected);
        session.set_eager(false)?;
        println!("restored owners {weights:?}, eager and graph exact");
        Ok(())
    })
}

#[test]
#[ignore = "requires the default GGUF shards and exclusive access to the Ada GPU"]
fn fitted_server_restores_warm_logits() -> io::Result<()> {
    let capacity = std::env::var("QWEN_FITTED_TEST_CAPACITY")
        .expect("set QWEN_FITTED_TEST_CAPACITY")
        .parse::<u32>()
        .expect("valid capacity");
    let model = open_model();
    let weights = unsafe { model.map_weights()? };
    let mut session = Session::load_fitted_server(Arc::clone(&model), &weights, capacity)?;
    status(
        unsafe { ffi::qw_baseline_split_probe(session.context.0.as_ptr()) },
        "check fitted routing rollback after timeout and non-finite routing",
    )?;
    let fixture = fixture();
    let mut next = session.prefill_prompt(&fixture.prompt_ids, || Ok(()))?;
    for _ in 0..128 {
        next = session.step_greedy(next)?;
    }
    let base = session.position();
    let (swaps, _) = session.fitted_activity()?;
    assert!(swaps > 0);
    session.save_checkpoint()?;
    let suffix = &fixture.prompt_ids[..103];
    let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
    let expected = session.step_logits(first)?.to_vec();
    session.restore_checkpoint()?;
    assert_eq!(session.position(), base);
    let replay = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
    assert_eq!(replay, first);
    let actual = session.step_logits(replay)?;
    assert_eq!(actual.len(), VOCAB);
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(left, right)| { left.is_finite() && left.to_bits() == right.to_bits() })
    );
    assert_eq!(session.position(), base + suffix.len() + 1);
    let (_, mapped) = session.fitted_activity()?;
    assert!(mapped > 0);
    println!("fitted capacity={capacity} swaps={swaps} mapped_ranks={mapped} warm_replay=exact");
    Ok(())
}

#[test]
#[ignore = "requires GGUF shards, the RTX Ada device and QWEN_VRAM_HOLD"]
fn requests_with_vram_pressure() {
    use std::{
        io::{BufRead, BufReader},
        process::{Command, Stdio},
    };

    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let profile = Path::new("profiles/default.qprof");
    let mut session =
        Session::load_server(model.clone(), &weights, 4096, false, Some(profile), false).unwrap();
    let fixture = fixture();
    let run = |session: &mut Session<'_>| -> std::io::Result<[u32; 5]> {
        session.reset()?;
        let mut ids = [0; 5];
        ids[0] = session.prefill_prompt(&fixture.prompt_ids, || Ok(()))?;
        for i in 1..ids.len() {
            ids[i] = session.step_greedy(ids[i - 1])?;
        }
        Ok(ids)
    };
    let before = session.budget().unwrap().vram_free_bytes;
    // Leave room for the helper's WDDM context as well as its explicit allocation.
    let hold = before.checked_sub(470 << 20).unwrap();
    let mut child = Command::new(env_path("QWEN_VRAM_HOLD"))
        .arg(hold.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let input = child.stdin.take().unwrap();
    let mut report = String::new();
    let read = BufReader::new(child.stdout.take().unwrap()).read_line(&mut report);
    let result = (|| -> Result<[u32; 5], Box<dyn std::error::Error>> {
        read?;
        let helper_free: u64 = report.trim().parse()?;
        let free = session.budget()?.vram_free_bytes;
        let mib = (1 << 20) as f64;
        eprintln!(
            "vram_hold before_mib={:.3} held_mib={:.3} helper_free_mib={:.3} free_mib={:.3}",
            before as f64 / mib,
            hold as f64 / mib,
            helper_free as f64 / mib,
            free as f64 / mib
        );
        if !(200 << 20..=400 << 20).contains(&free) {
            return Err(format!("expected approximately 300 MiB free, got {free} bytes").into());
        }
        let mut first = None;
        for request in 1..=20 {
            let started = Instant::now();
            let ids = run(&mut session).map_err(|err| format!("request {request}: {err}"))?;
            let expected = *first.get_or_insert(ids);
            if ids != expected {
                return Err(
                    format!("request {request}: expected {expected:?}, got {ids:?}").into(),
                );
            }
            eprintln!(
                "request={request} elapsed_s={:.6} ids={ids:?}",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(first.unwrap())
    })();
    drop(input);
    assert!(child.wait().unwrap().success());
    assert_eq!(result.unwrap(), run(&mut session).unwrap());
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn prefill_allocation_failure_preserves_checkpoint() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let profile = Path::new("profiles/default.qprof");
    let mut session =
        Session::load_server(model.clone(), &weights, 4096, false, Some(profile), false).unwrap();
    let fixture = fixture();
    let (prefix, suffix) = fixture.prompt_ids.split_at(156);
    session.prefill_prompt(prefix, || Ok(())).unwrap();
    session.save_checkpoint().unwrap();
    let expected = session.prefill_prompt(suffix, || Ok(())).unwrap();
    let expected_next = session.step_greedy(expected).unwrap();
    session.restore_checkpoint().unwrap();
    session.fail_next_prefill_allocation().unwrap();
    let failure = session.prefill_prompt(suffix, || Ok(())).unwrap_err();
    assert_eq!(failure.kind(), std::io::ErrorKind::OutOfMemory, "{failure}");
    assert_eq!(session.position(), prefix.len());
    assert_eq!(session.prefill_prompt(suffix, || Ok(())).unwrap(), expected);
    assert_eq!(session.step_greedy(expected).unwrap(), expected_next);
    let predictions = [expected, expected_next].len();
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": format!("{:?}", failure.kind()), "checkpoint": prefix.len(),
                           "predictions": predictions})
    );
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn runtime_allocation_failure_recovers_graph_checkpoint_and_window() {
    use crate::runtime::TestCudaAllocation;
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let profile = Path::new("profiles/default.qprof");
    let mut session =
        Session::load_window_profile(model.clone(), &weights, 4096, false, Some(profile), true)
            .unwrap();
    let assert_oom = |error: std::io::Error| {
        assert_eq!(error.kind(), std::io::ErrorKind::OutOfMemory, "{error}");
    };
    let fixture = fixture();
    let prefix = &fixture.prompt_ids[..156];
    let first = session.prefill_prompt(prefix, || Ok(())).unwrap();
    let base = session.position();
    session.save_checkpoint().unwrap();
    let second = session.step_greedy(first).unwrap();
    let third = session.step_greedy(second).unwrap();
    session.restore_checkpoint().unwrap();

    session
        .fail_next_cuda_allocation(TestCudaAllocation::Graph)
        .unwrap();
    assert_oom(session.step_greedy(first).unwrap_err());
    session.restore_checkpoint().unwrap();
    assert_eq!(session.step_greedy(first).unwrap(), second);

    session
        .fail_next_cuda_allocation(TestCudaAllocation::Checkpoint)
        .unwrap();
    assert_oom(session.save_checkpoint().unwrap_err());
    session.restore_checkpoint().unwrap();
    assert_eq!(session.position(), base);
    assert_eq!(session.step_greedy(first).unwrap(), second);

    session
        .fail_next_cuda_allocation(TestCudaAllocation::Checkpoint)
        .unwrap();
    assert_oom(session.restore_checkpoint().unwrap_err());
    assert_eq!(session.position(), base);
    assert_eq!(session.step_greedy(first).unwrap(), second);
    session.restore_checkpoint().unwrap();

    let mut predicted = [0; 2];
    session
        .fail_next_cuda_allocation(TestCudaAllocation::WindowEvent)
        .unwrap();
    assert_oom(
        session
            .begin_window(&[first, second], &mut predicted)
            .unwrap_err(),
    );
    assert_eq!(session.position(), base);
    session
        .begin_window(&[first, second], &mut predicted)
        .unwrap();
    assert_eq!(predicted, [second, third]);
    session.accept_window(0).unwrap();
    assert_eq!(session.step_greedy(first).unwrap(), second);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"faults": 4, "window_predictions": predicted.len()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn rollback() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, true)
            .unwrap();
    let ids = fixture().prompt_ids;
    session
        .with_active_workers(|session| {
            let base = 2047;
            for &id in &ids[..base] {
                session.ingest(id)?;
            }
            session.save_checkpoint()?;
            let mut bank = 0;
            for _ in 0..2 {
                for k in 2..=8 {
                    let mut next = [0; 8];
                    let proposal = &ids[base..base + k];
                    for accepted in 0..=k {
                        session.restore_checkpoint()?;
                        let expected_id = match accepted {
                            0 => None,
                            1 => Some(session.step_greedy(proposal[0])?),
                            _ => {
                                session.verify_window(
                                    &proposal[..accepted],
                                    &mut next[..accepted],
                                    None,
                                )?;
                                Some(next[accepted - 1])
                            }
                        };
                        let continuation = &ids[base + accepted..base + accepted + 2];
                        let mut expected = Vec::with_capacity(continuation.len());
                        for &id in continuation {
                            expected.push(session.step_logits(id)?.to_vec());
                        }

                        session.restore_checkpoint()?;
                        session.begin_window(proposal, &mut next[..k])?;
                        assert_eq!(session.position(), base);
                        assert!(session.save_checkpoint().is_err());
                        assert!(session.accept_window(k + 1).is_err());
                        assert_eq!(
                            session.accept_window(accepted)?,
                            expected_id,
                            "bank={bank} k={k} j={accepted}"
                        );
                        assert_eq!(session.position(), base + accepted);
                        for (&id, want) in continuation.iter().zip(&expected) {
                            let got = session.step_logits(id)?;
                            assert!(
                                got.iter()
                                    .zip(want)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "rollback continuation differs at bank={bank} k={k} j={accepted}"
                            );
                        }
                    }
                    println!("F2 rollback bank={bank} k={k} j=0..{k} exact");
                    bank ^= 1;
                }
            }

            session.restore_checkpoint()?;
            let expected = session.step_logits(ids[base])?.to_vec();
            for fail_replay in [false, true] {
                session.restore_checkpoint()?;
                let proposal = &ids[base..base + 4];
                let mut next = [0; 4];
                let error = if fail_replay {
                    session.begin_window(proposal, &mut next)?;
                    session.set_cpu_test_mode(2);
                    session.accept_window(1).unwrap_err()
                } else {
                    session.set_cpu_test_mode(2);
                    session.begin_window(proposal, &mut next).unwrap_err()
                };
                assert!(error.to_string().ends_with("backend status 8"));
                assert_eq!(session.position(), base);
                assert!(session.accept_window(0).is_err());
                let got = session.step_logits(ids[base])?;
                assert!(
                    got.iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            Ok(())
        })
        .unwrap();
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn rollback_waits_for_late_owner_before_reuse() {
    unsafe extern "C" fn ignore_logits(
        _: *mut std::ffi::c_void,
        _: *const f32,
        _: i32,
        _: i32,
    ) -> i32 {
        0
    }
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, true)
            .unwrap();
    let ids = fixture().prompt_ids;
    let expected = session
        .with_active_workers(|session| {
            session.ingest(ids[0])?;
            session.ingest(ids[1])?;
            session.save_checkpoint()?;
            let expected = session.step_logits(ids[2])?.to_vec();
            session.restore_checkpoint()?;
            session.activate_diagnostic_workers()?;
            let ctx = session.context.0.as_ptr();
            let rows = [
                generation::token_input(&session.plan, 2, ids[2], [Some(ids[1]), Some(ids[0])])?,
                generation::token_input(&session.plan, 3, ids[3], [Some(ids[2]), Some(ids[1])])?,
            ];
            let mut next = [0; 2];
            let mut output = generation::TokenOutput::default();
            let mut begin = || unsafe {
                ffi::qw_window_begin(
                    ctx,
                    rows.as_ptr(),
                    2,
                    next.as_mut_ptr(),
                    &mut output,
                    std::ptr::null_mut(),
                )
            };
            session.simulate_cpu_stall();
            assert_eq!(begin(), 4);
            let detach = unsafe { ffi::qw_set_doorbells(ctx, std::ptr::null_mut(), 0) };
            assert_eq!(detach, 1, "the timed-out CPU job still owns the mapped job");
            assert_eq!(begin(), 1, "a new window must wait for the old CPU receipt");
            let mut readings = [0];
            let probe = unsafe { ffi::qw_doorbell_probe(ctx, 1, readings.as_mut_ptr()) };
            assert_eq!(probe, 1);
            let legacy = unsafe {
                ffi::qw_prefill(
                    ctx,
                    rows.as_ptr(),
                    2,
                    0,
                    ignore_logits,
                    std::ptr::null_mut(),
                    &mut output,
                )
            };
            assert_eq!(legacy, 1);
            let mut input = std::ptr::null_mut();
            let mut reply = std::ptr::null_mut();
            status(
                unsafe { ffi::qw_token_io(ctx, &mut input, &mut reply) },
                "map existing token I/O",
            )?;
            let first =
                generation::token_input(&session.plan, 2, ids[2], [Some(ids[1]), Some(ids[0])])?;
            let decode = unsafe {
                input.write(first);
                ffi::qw_decode(ctx, input, reply, std::ptr::null_mut())
            };
            assert_eq!(decode, 1);
            Ok(expected)
        })
        .unwrap();
    let actual = session.step_logits(ids[2]).unwrap();
    assert_eq!(actual.len(), expected.len());
    assert!(!actual.is_empty());
    assert!(
        actual
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "late_owner", "matched_logits": actual.len()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn short_suffix_waits_for_late_owner_after_restore() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, false)
            .unwrap();
    let fixture = fixture();
    let ids = &fixture.prompt_ids[..4];
    session
        .with_active_workers(|session| {
            session.ingest(ids[0])?;
            session.ingest(ids[1])?;
            session.save_checkpoint()?;
            session.ingest(ids[2])?;
            let expected = session.step_logits(ids[3])?.to_vec();

            session.restore_checkpoint()?;
            let ctx = session.context.0.as_ptr();
            let rows = [
                generation::token_input(&session.plan, 2, ids[2], [Some(ids[1]), Some(ids[0])])?,
                generation::token_input(&session.plan, 3, ids[3], [Some(ids[2]), Some(ids[1])])?,
            ];
            let mut output = generation::TokenOutput::default();
            session.simulate_cpu_stall();
            // Exercise the C ABI before the Rust wrapper can drain the worker.
            let error = unsafe {
                ffi::qw_window_prefill(ctx, rows.as_ptr(), 2, 1, &mut output, std::ptr::null_mut())
            };
            assert_eq!(error, 4);
            assert_eq!(session.position(), 2);
            session.restore_checkpoint()?;

            let detach = unsafe { ffi::qw_set_doorbells(ctx, std::ptr::null_mut(), 0) };
            assert_eq!(detach, 1, "the late CPU worker still owns the mapped job");
            let started = Instant::now();
            loop {
                match session.prefill_short_suffix(&ids[2..], true) {
                    Ok((id, actual)) => {
                        assert_eq!(id, greedy(&expected)?);
                        assert_eq!(actual.len(), expected.len());
                        assert!(
                            actual
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        );
                        break;
                    }
                    Err(error)
                        if error.to_string().ends_with("backend status 1")
                            && started.elapsed() < std::time::Duration::from_secs(2) =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => return Err(error),
                }
            }
            assert_eq!(session.position(), 4);
            println!("qwenstein test evidence {}", serde_json::json!({"fault": "late_owner", "position": session.position(), "matched_logits": expected.len()}));
            Ok(())
        })
        .unwrap();
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn window_invariance() {
    const VOCAB: usize = crate::embedding::VOCAB;
    const WIDTHS: [usize; 7] = [2, 3, 4, 5, 6, 7, 8];
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, false)
            .unwrap();
    let Fixture {
        prompt_ids,
        cold_output_ids,
        warm_suffix_ids,
        ..
    } = fixture();
    let ids: Vec<_> = prompt_ids
        .into_iter()
        .chain(cold_output_ids.into_iter().take(63))
        .chain(warm_suffix_ids)
        .collect();
    let mut actual = vec![0.0; 8 * VOCAB];
    session
        .with_active_workers(|session| {
            for base in [2, 2047, 3647] {
                for &id in &ids[session.position()..base] {
                    session.ingest(id)?;
                }
                session.save_checkpoint()?;
                let inputs = &ids[base..base + 8];
                let mut expected = Vec::new();
                for &id in inputs {
                    expected.push(session.step_logits(id)?.to_vec());
                }
                for k in WIDTHS {
                    session.restore_checkpoint()?;
                    let mut next = [u32::MAX; 8];
                    let rows = &mut actual[..k * VOCAB];
                    session.verify_window(&inputs[..k], &mut next[..k], Some(rows))?;
                    assert_eq!(session.position(), base + k);
                    for (col, (got, want)) in rows.chunks_exact(VOCAB).zip(&expected).enumerate() {
                        assert!(got.iter().all(|value| value.is_finite()));
                        let want_id = greedy(want)?;
                        assert_eq!(greedy(got)?, next[col]);
                        let runner_up = want.iter().enumerate().filter(|(i, _)| *i != want_id as usize)
                            .map(|(_, &value)| value).fold(f32::NEG_INFINITY, f32::max);
                        let margin = want[want_id as usize] - runner_up;
                        let (relative, max_abs) = super::test_ops::diff(got, want);
                        println!("F1 base={base} k={k} col={col} rel_l2={relative:.8} max_abs={max_abs:.8} id={} reference={want_id} margin={margin:.6}", next[col]);
                        if margin >= 2.0 {
                            assert_eq!(next[col], want_id, "base={base} k={k} col={col}");
                        }
                    }
                    if base == 2047 && matches!(k, 2 | 4 | 8) {
                        let first_row = rows[..VOCAB].to_vec();
                        let mut different = [ids[0]; 8];
                        different[0] = inputs[0];
                        session.restore_checkpoint()?;
                        session.verify_window(&different[..k], &mut next[..k], Some(rows))?;
                        assert!(rows[..VOCAB].iter().zip(&first_row).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "future tokens affect window k={k}");
                    }
                }
                session.restore_checkpoint()?;
            }

            let base = session.position();
            let inputs = &ids[base..base + 8];
            let mut single = [0.0; 3];
            for elapsed in &mut single {
                session.restore_checkpoint()?;
                let start = Instant::now();
                session.step_greedy(inputs[0])?;
                *elapsed = start.elapsed().as_secs_f64();
            }
            single.sort_unstable_by(f64::total_cmp);
            for k in WIDTHS {
                let mut time = [0.0; 3];
                let mut next = [0; 8];
                for elapsed in &mut time {
                    session.restore_checkpoint()?;
                    let start = Instant::now();
                    session.verify_window(&inputs[..k], &mut next[..k], None)?;
                    *elapsed = start.elapsed().as_secs_f64();
                }
                time.sort_unstable_by(f64::total_cmp);
                println!("F1 k={k} window_ms={:.6} step_ms={:.6} ratio={:.6}", time[1] * 1000.0,
                    single[1] * 1000.0, time[1] / single[1]);
            }
            if let Ok(width) = std::env::var("QWENSTEIN_ENGINE_WINDOW_CAPTURE") {
                let width = width.parse::<usize>().unwrap();
                assert!(WIDTHS.contains(&width));
                session.restore_checkpoint()?;
                let mut next = [0; 8];
                status(unsafe { ffi::qw_profiler(1) }, "start window CUDA trace")?;
                let result = session.verify_window(&inputs[..width], &mut next[..width], None);
                status(unsafe { ffi::qw_profiler(0) }, "stop window CUDA trace")?;
                result?;
            }
            Ok(())
        })
        .unwrap();
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn eager_smoke_and_recovery() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session = Session::load_decode(Arc::clone(&model), &weights, 4096, true).unwrap();
    let ids = fixture().prompt_ids;
    let start = Instant::now();
    for &id in &ids[..16] {
        session.ingest(id).unwrap();
    }
    session.save_checkpoint().unwrap();
    for &id in &ids[16..20] {
        session.ingest(id).unwrap();
    }
    let expected = session.step_logits(ids[20]).unwrap().to_vec();
    let top = greedy(&expected).unwrap();
    assert!(expected.iter().all(|value| value.is_finite()));
    let span = start.elapsed().as_secs_f64();
    println!(
        "prefix=21 eager_s={span:.5} top={top} last_misses={}",
        session.last_misses()
    );
    assert_eq!(session.recovery_attempts().unwrap(), (0, 0));
    for test_mode in [0, 4, 1, 2] {
        session.restore_checkpoint().unwrap();
        for &id in &ids[16..20] {
            session.ingest(id).unwrap();
        }
        session.set_cpu_test_mode(test_mode);
        let started = Instant::now();
        assert_eq!(session.step_greedy(ids[20]).unwrap(), top);
        assert_eq!(session.position(), 21);
        if test_mode == 4 {
            assert!(started.elapsed() >= std::time::Duration::from_millis(100));
        }
        let expected_recovery = match test_mode {
            0 | 4 => (0, 0),
            1 => (1, 0),
            _ => (1, 1),
        };
        assert_eq!(session.recovery_attempts().unwrap(), expected_recovery);
    }
    session.restore_checkpoint().unwrap();
    for &id in &ids[16..20] {
        session.ingest(id).unwrap();
    }
    session.simulate_cpu_stall();
    let retry = session.step_logits(ids[20]).unwrap();
    assert!(
        retry
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(session.position(), 21);
    let recovery = session.recovery_attempts().unwrap();
    assert_eq!(recovery, (2, 1));
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"recovery": recovery, "position": session.position()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn checkpoint_restore() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session = Session::load_decode(Arc::clone(&model), &weights, 4096, true).unwrap();
    restore_frozen_checkpoint(&mut session);
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn checkpoint_restore_static() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    restore_frozen_checkpoint(&mut session);
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn adapt_replay_exact() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, true).unwrap();
    let fixture = fixture();
    let (prefix, suffix) = fixture.prompt_ids[..58].split_at(8);
    for &id in prefix {
        session.ingest(id).unwrap();
    }
    assert!(
        session.adapt_journal().1,
        "checkpoint needs a pending round"
    );
    session.save_checkpoint().unwrap();

    let expected: Vec<_> = suffix
        .iter()
        .map(|&id| {
            let (next, logits) = session.step_logits_and_id(id).unwrap();
            (next, logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        })
        .collect();
    let journal = session.adapt_journal();
    assert!(journal.0 >= 3);
    session.restore_checkpoint().unwrap();
    for (i, (&id, (want_id, want_logits))) in suffix.iter().zip(expected).enumerate() {
        // The first input of this round can activate a queued generation before its CPU job.
        if i == 19 {
            session.simulate_cpu_stall();
        }
        let (next, logits) = session.step_logits_and_id(id).unwrap();
        assert_eq!(next, want_id, "input {i}");
        assert!(
            logits.iter().map(|x| x.to_bits()).eq(want_logits),
            "input {i}"
        );
    }
    assert_eq!(session.recovery_attempts().unwrap(), (1, 0));
    assert_eq!(session.adapt_journal(), journal);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "cpu_delay", "positions": suffix.len()})
    );
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn adapt_restore_prefill() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, true).unwrap();
    let fixture = fixture();
    let ids = &fixture.prompt_ids;
    for &id in &ids[..8] {
        session.ingest(id).unwrap();
    }
    assert!(session.adapt_journal().1, "prefill needs a pending round");
    session.save_checkpoint().unwrap();
    let mut run = |stall| {
        let first = session.prefill_prompt(&ids[8..101], || Ok(())).unwrap();
        let rows: Vec<_> = ids[101..133]
            .iter()
            .enumerate()
            .map(|(i, &id)| {
                if stall && i == 23 {
                    session.simulate_cpu_stall();
                }
                let (next, logits) = session.step_logits_and_id(id).unwrap();
                (next, logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
            })
            .collect();
        let journal = session.adapt_journal();
        assert!(journal.0 >= 3);
        session.restore_checkpoint().unwrap();
        (first, rows, journal)
    };
    let expected = run(false);
    assert!(expected == run(true), "batched prefill replay diverged");
    assert_eq!(session.recovery_attempts().unwrap(), (1, 0));
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "cpu_delay", "positions": expected.1.len()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, captured M21 IDs and exclusive RTX Ada device"]
fn adapt_deterministic() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let prompt: Vec<u32> =
        serde_json::from_slice(&std::fs::read(env_path("QWENSTEIN_ENGINE_ADAPT_REPLAY")).unwrap())
            .unwrap();
    assert!(prompt.len() + 320 <= 4096);
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, true).unwrap();
    let mut run = || {
        session.reset().unwrap();
        let first = session.prefill_prompt(&prompt, || Ok(())).unwrap();
        let mut ids = vec![first];
        let mut logits = Vec::with_capacity(320 * crate::embedding::VOCAB);
        for _ in 0..320 {
            let token = *ids.last().unwrap();
            let (next, row) = session.step_logits_and_id(token).unwrap();
            logits.extend(row.iter().map(|x| x.to_bits()));
            ids.push(next);
        }
        let journal = session.adapt_journal();
        assert!(journal.0 >= 3);
        (ids, logits, journal)
    };
    let expected = run();
    assert!(expected == run(), "adaptive M21 continuations diverged");
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"matching_ids": expected.0.len()})
    );
}

fn restore_frozen_checkpoint(session: &mut Session<'_>) {
    let fixture = fixture();
    let start = Instant::now();
    for id in fixture
        .prompt_ids
        .into_iter()
        .chain(fixture.cold_output_ids.into_iter().take(63))
    {
        session.ingest(id).unwrap();
    }
    assert_eq!(session.position(), 3647);
    println!(
        "checkpoint prefix=3647 elapsed_s={:.3}",
        start.elapsed().as_secs_f64()
    );
    session.save_checkpoint().unwrap();
    let suffix = fixture
        .warm_suffix_ids
        .into_iter()
        .chain([fixture.warm_output_ids[0]]);
    let expected: Vec<_> = suffix
        .clone()
        .map(|id| {
            let logits = session.step_logits(id).unwrap().to_vec();
            (greedy(&logits).unwrap(), logits)
        })
        .collect();
    assert_eq!(expected.len(), 16);
    let positions = expected.len();
    session.restore_checkpoint().unwrap();
    for (id, (want_id, want)) in suffix.zip(expected) {
        let got = session.step_logits(id).unwrap();
        assert_eq!(greedy(got).unwrap(), want_id);
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert_eq!(session.position(), 3663);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"prefix": 3647, "positions": positions})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn prefill_matches_decode_fixture() {
    const HEAD_INPUT: i32 = 6;
    const PREFILL_HEAD_INPUT: i32 = 7;
    const WIDTH: usize = crate::embedding::WIDTH;
    const VOCAB: usize = crate::embedding::VOCAB;
    let trace = std::env::var_os("QWENSTEIN_ENGINE_E2_TRACE").is_some_and(|value| value == "1");
    let mut decode_layers = vec![0.0; if trace { 40 * 6 * WIDTH } else { 0 }];
    let mut prefill_layers = decode_layers.clone();
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let fixture = fixture();
    let ids = &fixture.prompt_ids;
    session
        .with_active_workers(|session| {
            for &id in &ids[..ids.len() - 1] {
                session.ingest(id)?;
            }
            Ok(())
        })
        .unwrap();
    let (expected_id, expected) = with_layer_probe(&mut session, &mut decode_layers, |s| {
        s.step_logits_and_id(ids[ids.len() - 1])
            .map(|(id, row)| (id, row.to_vec()))
    })
    .unwrap();
    let mut head_input = [0.0; WIDTH];
    op(&session, HEAD_INPUT, 0, &0u32, &mut head_input);
    session.reset().unwrap();
    let start = Instant::now();
    let mut candidate = Vec::new();
    let candidate_id = with_layer_probe(&mut session, &mut prefill_layers, |s| {
        s.prefill_chunk(ids, false, |first, logits| {
            assert_eq!(first, ids.len() - 1);
            assert_eq!(logits.len(), VOCAB);
            candidate.extend_from_slice(logits);
            Ok(())
        })
    })
    .unwrap();
    assert_eq!(session.position(), ids.len());
    let elapsed = start.elapsed().as_secs_f64();
    let mut candidate_input = [0.0f32; WIDTH];
    op(&session, PREFILL_HEAD_INPUT, 0, &0u32, &mut candidate_input);
    let cosine = dot(&expected, &candidate)
        / (dot(&expected, &expected) * dot(&candidate, &candidate)).sqrt();
    let head = tensor(&session.plan, -1, crate::runtime::plan::Role::Head);
    let kernel = RowKernel::new(GgmlType::Q8_0, WIDTH).unwrap();
    let stride = kernel.row_bytes();
    // D.1 compares a single projection on a common input. Decode and prefill
    // reach the head with different activations, even for identical input IDs.
    let compare_head = |mode: &str, input: &[f32], logits: &[f32]| {
        let mut encoding = vec![0; kernel.activation_words()];
        let activation = kernel.encode(input, &mut encoding).unwrap();
        let mut row = [0.0; WIDTH];
        let mut exact_norm = 0.0;
        let mut cpu_norm = 0.0;
        let mut cpu_gpu_dot = 0.0;
        let mut cpu_err = 0.0;
        let mut gpu_err = 0.0;
        let mut cross_err = 0.0;
        for ((weights, &gpu), &prefill) in head.chunks_exact(stride).zip(logits).zip(&candidate) {
            kernel.decode(weights, &mut row).unwrap();
            let exact = dot(&row, input);
            let cpu = f64::from(kernel.dot(weights, &activation).unwrap());
            let gpu = f64::from(gpu);
            exact_norm += exact * exact;
            cpu_norm += cpu * cpu;
            cpu_gpu_dot += cpu * gpu;
            cpu_err += (cpu - exact).powi(2);
            gpu_err += (gpu - exact).powi(2);
            cross_err += (f64::from(prefill) - exact).powi(2);
        }
        let cpu_rel = (cpu_err / exact_norm).sqrt();
        let gpu_rel = (gpu_err / exact_norm).sqrt();
        let common_cosine = cpu_gpu_dot / (cpu_norm * dot(logits, logits)).sqrt();
        let limit = 1.5 * cpu_rel + 1e-6;
        println!(
            "E2 head D.1 {mode} cosine={common_cosine:.10} gpu_rel={gpu_rel:.9} cpu_ggml_rel={cpu_rel:.9} rel_limit={limit:.9}"
        );
        (
            common_cosine >= 0.9999 && gpu_rel <= limit,
            gpu_rel,
            (cross_err / exact_norm).sqrt(),
        )
    };
    let (decode_pass, reference_rel, candidate_rel) =
        compare_head("decode", &head_input, &expected);
    let (prefill_pass, candidate_own_rel, _) =
        compare_head("prefill", &candidate_input, &candidate);
    let input_cosine = dot(&head_input, &candidate_input)
        / (dot(&head_input, &head_input) * dot(&candidate_input, &candidate_input)).sqrt();
    let input_relative = super::test_ops::diff(&candidate_input, &head_input).0;
    println!(
        "E2 locate final head own_input_ref64_rel={candidate_own_rel:.9} mixed_cos={input_cosine:.10} mixed_rel={input_relative:.9}"
    );
    for (layer, (a, b)) in decode_layers
        .chunks_exact(6 * WIDTH)
        .zip(prefill_layers.chunks_exact(6 * WIDTH))
        .enumerate()
    {
        let relative =
            |range: std::ops::Range<usize>| super::test_ops::diff(&b[range.clone()], &a[range]).0;
        println!(
            "E2 layer={layer} attn_mixed_rel={:.8e} ffn_mixed_rel={:.8e} residual_rel={:.8e}",
            relative(0..WIDTH),
            relative(WIDTH..2 * WIDTH),
            relative(2 * WIDTH..6 * WIDTH)
        );
    }
    println!(
        "fixture rows={} prefill_s={elapsed:.6} id_decode={expected_id} id_prefill={candidate_id} fixture_v1_id={} cosine={cosine:.10} rel_decode={reference_rel:.9} rel_prefill={candidate_rel:.9} free_mib={}",
        ids.len(),
        fixture.cold_output_ids[0],
        session.budget().unwrap().vram_free_bytes / (1024 * 1024)
    );
    assert_eq!(expected_id, fixture.cold_output_ids[0]);
    assert_eq!(candidate_id, fixture.cold_output_ids[0]);
    assert!(decode_pass, "decode head failed common-input D.1");
    assert!(prefill_pass, "prefill head failed common-input D.1");
}

fn with_layer_probe<T>(
    session: &mut Session<'_>,
    output: &mut [f32],
    run: impl FnOnce(&mut Session<'_>) -> io::Result<T>,
) -> io::Result<T> {
    if output.is_empty() {
        return run(session);
    }
    assert_eq!(output.len(), 40 * 6 * crate::embedding::WIDTH);
    session.set_eager(true)?;
    let input = 0u32;
    let output_ptr = output.as_mut_ptr();
    let set_probe = |session: &Session<'_>, mode| {
        // The diagnostic copies the last row of each layer and is fenced before unbinding.
        status(
            unsafe {
                ffi::qw_op(
                    session.context.0.as_ptr(),
                    8,
                    mode,
                    (&raw const input).cast(),
                    output_ptr.cast(),
                )
            },
            "bind E2 layer probe",
        )
    };
    set_probe(session, 1)?;
    let result = run(session);
    set_probe(session, 0)?;
    session.set_eager(false)?;
    result
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn prefill_layer_probe_records_batched_experts() {
    const ROWS: usize = 64;
    const WIDTH: usize = crate::embedding::WIDTH;
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut layers = vec![f32::NAN; 40 * 6 * WIDTH];
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let prompt = fixture().prompt_ids;
    assert!(session.uses_prefill_jobs(ROWS));
    let selected_jobs = with_layer_probe(&mut session, &mut layers, |session| {
        let selected_jobs = session.uses_prefill_jobs(ROWS);
        session.prefill_chunk(&prompt[..ROWS], false, |_, _| Ok(()))?;
        Ok(selected_jobs)
    })
    .unwrap();
    assert!(session.uses_prefill_jobs(ROWS));
    assert!(selected_jobs, "the layer probe must use batched experts");
    for (layer, values) in layers.chunks_exact(6 * WIDTH).enumerate() {
        for (part, values) in [
            ("attention input", &values[..WIDTH]),
            ("post-FFN residual", &values[2 * WIDTH..]),
        ] {
            assert!(
                values.iter().all(|value| value.is_finite())
                    && values.iter().any(|&value| value != 0.0),
                "layer {layer} {part} was not recorded"
            );
        }
    }
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn prefill_rejected_callback_keeps_committed_prefix() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let ids = fixture().prompt_ids;
    session
        .prefill_chunk(&ids[..13], false, |_, _| Ok(()))
        .unwrap();
    session.save_checkpoint().unwrap();
    let expected = session.step_logits(ids[13]).unwrap().to_vec();
    session.restore_checkpoint().unwrap();
    let ends = [31, 149];
    for end in ends {
        let error = session
            .prefill_chunk(&ids[13..end], true, |_, _| {
                Err(io::Error::other("discard test rows"))
            })
            .unwrap_err();
        assert_eq!(error.to_string(), "discard test rows");
        assert_eq!(session.position(), 13);
        let got = session.step_logits(ids[13]).unwrap();
        assert!(
            got.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        session.restore_checkpoint().unwrap();
        assert_eq!(session.position(), 13);
    }
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "request_callback", "recovered": ends.len(), "position": session.position()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, batch prefill and exclusive RTX Ada device"]
fn server_prefill_restores_prompt_frontier() {
    server_prefill_recovery(false);
}

#[test]
#[ignore = "requires original GGUF shards, batch prefill and exclusive RTX Ada device"]
fn server_adaptive_prefill_restores_prompt_frontier() {
    server_prefill_recovery(true);
}

fn server_prefill_recovery(adapt: bool) {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_server(Arc::clone(&model), &weights, 4096, false, None, adapt).unwrap();
    session.set_prefill_retry_for_test(false);
    let fixture = fixture();
    let ids = &fixture.prompt_ids;
    let base = 8;
    session.prefill_prompt(&ids[..base], || Ok(())).unwrap();
    session.save_checkpoint().unwrap();
    let adaptive_state = |session: &Session<'_>| {
        adapt.then(|| {
            (
                session.adapt_journal(),
                crate::runtime::adapt::snapshot_counts(session.context.0.as_ptr()).unwrap(),
                session.budget().unwrap().slot_generation,
            )
        })
    };
    let checkpoint = adaptive_state(&session);
    for count in [15, 64, 128] {
        let suffix = &ids[base..base + count];
        for stall in [false, true] {
            if stall && count < 64 {
                session.simulate_cpu_stall();
            } else if stall {
                session.simulate_prefill_cpu_stall();
            }
            let error = session
                .prefill_prompt(suffix, || {
                    Err(io::Error::other("request callback rejected"))
                })
                .unwrap_err();
            let wanted = if stall {
                "backend status 4"
            } else {
                "request callback rejected"
            };
            assert!(
                error.to_string().contains(wanted),
                "suffix {count}, stall {stall}: {error}"
            );
            assert_eq!(session.position(), base);
            assert!(
                adaptive_state(&session) == checkpoint,
                "suffix {count}, stall {stall}"
            );
            println!("prefill recovery suffix={count} stall={stall} position={base} error={error}");
        }
        let first = session.prefill_prompt(suffix, || Ok(())).unwrap();
        let continuation = session.step_logits(first).unwrap().to_vec();
        session.restore_checkpoint().unwrap();
        assert_eq!(session.prefill_prompt(suffix, || Ok(())).unwrap(), first);
        assert!(
            session
                .step_logits(first)
                .unwrap()
                .iter()
                .zip(continuation)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        session.restore_checkpoint().unwrap();
        assert!(
            adaptive_state(&session) == checkpoint,
            "suffix {count} replay"
        );
    }
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn recovery_replays_committed_prefill() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, false)
            .unwrap();
    let ids = fixture().prompt_ids;
    let end = 448;
    let tail = end + 13;

    let anchors = [0, 24, tail];
    for anchor in anchors {
        let prepare = |session: &mut Session<'_>| -> io::Result<()> {
            session.reset()?;
            if anchor == 24 {
                session.prefill_short_suffix(&ids[..anchor], false)?;
                session.save_checkpoint()?;
            }
            let start = session.position();
            session.prefill_chunk(&ids[start..end], false, |_, _| Ok(()))?;
            session.prefill_short_suffix(&ids[end..tail], false)?;
            if anchor == tail {
                session.save_checkpoint()?;
            }
            Ok(())
        };
        session
            .with_active_workers(|session| {
                prepare(session)?;
                let (expected_id, expected) = session.step_logits_and_id(ids[tail])?;
                let expected = expected.to_vec();

                prepare(session)?;
                let (timeouts, cpu_failures) = session.recovery_attempts()?;
                session.simulate_cpu_stall();
                let (actual_id, actual) = session.step_logits_and_id(ids[tail])?;
                assert_eq!(actual_id, expected_id, "anchor at {anchor}");
                assert_eq!(actual.len(), expected.len());
                assert!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "logits differ after recovery from anchor {anchor}"
                );
                assert_eq!(session.position(), tail + 1);
                assert_eq!(session.recovery_attempts()?, (timeouts + 1, cpu_failures));
                Ok(())
            })
            .unwrap();
    }
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "cpu_delay", "anchors": anchors, "position": session.position()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn recovery_failed_prefill_replay_returns_to_checkpoint() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, false)
            .unwrap();
    let ids = fixture().prompt_ids;
    let anchor = 24;
    let end = 448;

    session
        .with_active_workers(|session| {
            session.prefill_short_suffix(&ids[..anchor], false)?;
            session.save_checkpoint()?;
            let expected = session.prefill_chunk(&ids[anchor..end], false, |_, _| Ok(()))?;
            session.simulate_cpu_stall();
            session.simulate_prefill_replay_cpu_stall();
            let Err(error) = session.step_logits_and_id(ids[end]) else {
                panic!("failed replay published a token");
            };
            assert!(error.to_string().contains("backend status 4"), "{error}");
            assert_eq!(session.position(), anchor);
            assert_eq!(session.recovery_attempts()?, (1, 0));
            assert_eq!(
                session.prefill_chunk(&ids[anchor..end], false, |_, _| Ok(()))?,
                expected
            );
            println!("qwenstein test evidence {}", serde_json::json!({"fault": "prefill_replay_delay", "anchor": anchor, "position": session.position()}));
            Ok(())
        })
        .unwrap();
}

#[test]
#[ignore = "requires original GGUF shards, frozen 4K fixture and exclusive RTX Ada device"]
fn recovery_rejects_untracked_window_history() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_window_profile(Arc::clone(&model), &weights, 4096, false, None, false)
            .unwrap();
    let ids = fixture().prompt_ids;
    let anchor = 24;
    let end = anchor + 8;

    session
        .with_active_workers(|session| {
            session.prefill_short_suffix(&ids[..anchor], false)?;
            session.save_checkpoint()?;
            session.verify_window(&ids[anchor..end], &mut [0; 8], None)?;
            session.simulate_cpu_stall();
            let Err(error) = session.step_logits_and_id(ids[end]) else {
                panic!("untracked window history published a recovered token");
            };
            assert!(
                error.to_string().contains("cannot exactly replay"),
                "{error}"
            );
            assert_eq!(session.position(), anchor);
            assert_eq!(session.recovery_attempts()?, (1, 0));
            session.restore_checkpoint()?;
            assert_eq!(session.position(), anchor);
            println!(
                "qwenstein test evidence {}",
                serde_json::json!({"fault": "untracked_history", "position": session.position()})
            );
            Ok(())
        })
        .unwrap();
}

#[test]
#[ignore = "requires original GGUF shards, a route log path and exclusive RTX Ada device"]
fn server_route_capture_preserves_prefill_phases() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_server(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let ids = fixture().prompt_ids;
    session.prefill_prompt(&ids[..15], || Ok(())).unwrap();
    session.save_checkpoint().unwrap();
    let path = env_path("QWENSTEIN_ENGINE_ROUTE_LOG");
    let saved_routes = std::fs::read(&path).unwrap();
    let mut callbacks = 0;
    let error = session
        .prefill_prompt(&ids[15..30], || {
            callbacks += 1;
            if callbacks == 2 {
                return Err(io::Error::other("request callback rejected"));
            }
            Ok(())
        })
        .unwrap_err();
    assert_eq!(error.to_string(), "request callback rejected");
    assert_eq!(session.position(), 15);
    assert_eq!(std::fs::read(&path).unwrap(), saved_routes);
    let next = session.prefill_prompt(&ids[15..79], || Ok(())).unwrap();
    session.step_greedy(next).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(&bytes[..8], b"QWRT\x50\0\0\0");
    let records = bytes[8..].chunks_exact(1 + super::route_log::ROUTE_BYTES);
    assert!(records.remainder().is_empty());
    assert_eq!(records.len(), 80);
    assert!(
        records
            .enumerate()
            .all(|(i, row)| row[0] == u8::from(i == 79))
    );
    session.reset().unwrap();
    for &id in &ids[..78] {
        session.ingest(id).unwrap();
    }
    assert_eq!(session.prefill_greedy(ids[78]).unwrap(), next);
    session.step_greedy(next).unwrap();
    let replay = std::fs::read(path).unwrap();
    assert_eq!(&replay[..8], b"QWRT\xa0\0\0\0");
    assert_eq!(&replay[bytes.len()..], &bytes[8..]);
    let rows = (replay.len() - 8) / (1 + super::route_log::ROUTE_BYTES);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "request_callback", "route_rows": rows})
    );
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn prefill_budget_covers_session_and_first_chunk() {
    let capacity: u32 = std::env::var("QWEN_M1_CAPACITY").unwrap().parse().unwrap();
    assert!(matches!(capacity, 4096 | 16448 | 131072));
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_server(Arc::clone(&model), &weights, capacity, false, None, false).unwrap();
    let initial = session.budget().unwrap();
    if capacity == 4096 {
        assert_eq!(initial.slots_per_pool, [782, 2130, 730]);
    }
    let corpus: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/quality/kld/corpus.json")).unwrap();
    let ids: Vec<u32> = serde_json::from_value(corpus["sets"]["code"][0].clone()).unwrap();
    assert_eq!(ids.len(), 4096);
    let next = session.prefill_prompt(&ids, || Ok(())).unwrap();
    let after = session.budget().unwrap();
    assert_eq!(after.slots_per_pool, initial.slots_per_pool);
    assert_eq!(session.position(), ids.len());
    println!(
        "capacity={capacity} slots={:?} free_before={} free_after={} first={next}",
        after.slots_per_pool, initial.vram_free_bytes, after.vram_free_bytes
    );
    assert!(initial.vram_free_bytes >= 700 * 1024 * 1024);
    assert!(after.vram_free_bytes >= 700 * 1024 * 1024);
}

#[test]
#[ignore = "requires exclusive RTX Ada device"]
fn native_prefill_capability_matches_session_mode() {
    for (flags, expected) in [(0, 1), (1 << 15, 0)] {
        let config = Config {
            capacity: 64,
            max_window: 1,
            prefill_chunk: 64,
            flags,
            vram_reserve: 768 * 1024 * 1024,
        };
        let mut raw = std::ptr::null_mut();
        status(
            unsafe { ffi::qw_open(&config, &mut raw) },
            "open C ABI session",
        )
        .unwrap();
        let context = Context(NonNull::new(raw).unwrap(), None);
        assert_eq!(
            unsafe { ffi::qw_prefill_uses_jobs(context.0.as_ptr(), 64) },
            expected
        );
        println!("prefill capability flags={flags} jobs={expected}");
    }
}

#[test]
#[ignore = "requires an exclusive RTX Ada device"]
fn default_budget_caps_arena_and_preserves_prefill_lease() {
    const MIB: u64 = 1024 * 1024;
    let mut config = Config {
        capacity: 64,
        max_window: 1,
        prefill_chunk: 64,
        flags: FIT_EXPERT_BUDGET,
        vram_reserve: 700 * MIB,
    };
    let mut raw = std::ptr::null_mut();
    assert_eq!(unsafe { ffi::qw_open_budgeted(&config, 0, &mut raw) }, 0);
    let context = Context(NonNull::new(raw).unwrap(), None);
    let budget = context.stats().unwrap();
    assert_eq!(budget.expert_budget_bytes, 1536 * MIB);
    assert!(budget.vram_free_bytes >= 860 * MIB);
    assert_eq!(
        unsafe { ffi::qw_slots_configure(context.0.as_ptr(), [2048, 0, 0].as_ptr()) },
        2,
    );
    drop(context);

    config.vram_reserve = u64::MAX;
    assert_eq!(unsafe { ffi::qw_open_budgeted(&config, 0, &mut raw) }, 2);
    assert!(raw.is_null());
}

#[test]
#[ignore = "requires an exclusive RTX device with at least 6656 MiB free after setup"]
fn compact_prefill_admits_both_fixed_budgets() -> io::Result<()> {
    for (capacity, policy, free, rows, lease, expected) in [
        (65_536, Geometry::Compact, 6656, 4096, 1536, [206, 674, 240]),
        (
            65_536,
            Geometry::CompactFallback,
            6144,
            4096,
            1536,
            [157, 526, 168],
        ),
        (
            131_072,
            Geometry::Compact,
            6656,
            4096,
            1328,
            [134, 461, 145],
        ),
        (
            131_072,
            Geometry::CompactFallback,
            6144,
            2048,
            768,
            [76, 301, 90],
        ),
    ] {
        let context = Context::open_window(capacity, 8, false, true, None, false, policy)?;
        let receipt = context.1.as_ref().unwrap();
        assert_eq!(receipt.selected_free_bytes, free * MIB);
        let budget = context.stats()?;
        assert_eq!(budget.arena_bytes, (free - 700 - 384 - 160) * MIB);
        assert!(budget.vram_free_bytes >= 860 * MIB);
        assert!(budget.expert_budget_bytes >= lease * MIB);
        let admitted = |n| unsafe { ffi::qw_prefill_uses_jobs(context.0.as_ptr(), n) };
        assert_eq!(admitted(1024), 1);
        assert_eq!(admitted(rows), 1);
        assert_eq!(admitted(rows + 1), 0);
        let mut placement = Placement::bundled_profile()?;
        placement.fit_expert_budget(budget.expert_budget_bytes)?;
        let pools = placement
            .reserve_from_fit(budget.expert_budget_bytes)?
            .counts;
        assert_eq!(pools, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires an exclusive RTX Ada device"]
fn joined_prefill_respects_expert_lease_budget() {
    const MIB: u64 = 1024 * 1024;
    let config = Config {
        capacity: 8192,
        max_window: 1,
        prefill_chunk: 8192,
        flags: FIT_EXPERT_BUDGET,
        vram_reserve: 700 * MIB,
    };
    for (mib, joined) in [(2100, 0), (2756, 1)] {
        let mut raw = std::ptr::null_mut();
        status(
            unsafe { ffi::qw_open_budgeted(&config, mib * MIB, &mut raw) },
            "open C ABI prefill session with fixed expert budget",
        )
        .unwrap();
        let context = Context(NonNull::new(raw).unwrap(), None);
        assert_eq!(context.stats().unwrap().expert_budget_bytes, mib * MIB);
        assert_eq!(
            unsafe { ffi::qw_prefill_uses_jobs(context.0.as_ptr(), 4096) },
            1
        );
        assert_eq!(
            unsafe { ffi::qw_prefill_uses_jobs(context.0.as_ptr(), 8192) },
            joined,
            "expert budget {mib} MiB"
        );
        println!("expert budget={mib} joined={joined}");
    }
}

#[test]
#[ignore = "requires original GGUF shards, batch prefill and exclusive RTX Ada device"]
fn prefill_job_stall() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(model.clone(), &weights, 4096, false, None, false).unwrap();
    // Observe the failed attempt before an explicit retry.
    session.set_prefill_retry_for_test(false);
    let ids = fixture().prompt_ids;
    let (prefix, end) = (8, 136);
    session
        .prefill_chunk(&ids[..prefix], false, |_, _| Ok(()))
        .unwrap();
    session.save_checkpoint().unwrap();
    let mut expected = Vec::new();
    let expected_id = session
        .prefill_chunk(&ids[prefix..end], false, |_, logits| {
            expected.extend_from_slice(logits);
            Ok(())
        })
        .unwrap();
    let expected_decode = session.step_logits(ids[end]).unwrap().to_vec();
    session.restore_checkpoint().unwrap();
    session.simulate_prefill_cpu_stall();
    let error = session
        .prefill_chunk(&ids[prefix..end], false, |_, _| {
            panic!("published logits after prefill job timeout")
        })
        .unwrap_err();
    assert!(error.to_string().contains("backend status 4"), "{error}");
    assert_eq!(session.position(), prefix);
    let mut actual = Vec::new();
    let id = session
        .prefill_chunk(&ids[prefix..end], false, |_, logits| {
            actual.extend_from_slice(logits);
            Ok(())
        })
        .unwrap();
    assert_eq!(id, expected_id);
    assert_eq!(actual.len(), expected.len());
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert_eq!(session.position(), end);
    let decode = session.step_logits(ids[end]).unwrap();
    assert_eq!(decode.len(), expected_decode.len());
    assert!(
        decode
            .iter()
            .zip(expected_decode)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "prefill_cpu_delay", "rows": end - prefix,
                       "matched_logits": decode.len()})
    );
}

#[test]
#[ignore = "requires original GGUF shards, frozen fixture and exclusive RTX Ada device"]
fn prefill_gdn_phase_fixture() {
    let model = open_model();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let fixture = fixture();
    let mut expected = None;
    for repeat in 1..=3 {
        session.reset().unwrap();
        let trace = repeat == 1
            && std::env::var_os("QWENSTEIN_ENGINE_COUNT_LAUNCHES")
                .is_some_and(|value| value == "1");
        if trace {
            status(unsafe { ffi::qw_profiler(1) }, "start prefill CUDA trace").unwrap();
        }
        let start = Instant::now();
        let result = session.prefill_chunk(&fixture.prompt_ids, false, |_, _| Ok(()));
        if trace {
            status(unsafe { ffi::qw_profiler(0) }, "stop prefill CUDA trace").unwrap();
        }
        let id = result.unwrap();
        if let Some(expected) = expected {
            assert_eq!(id, expected, "repeat {repeat}");
        }
        expected = Some(id);
        println!(
            "E4 fixture repeat={repeat} prefill_s={:.6} id={id}",
            start.elapsed().as_secs_f64()
        );
    }
}

#[test]
#[ignore = "requires an exclusive supported CUDA GPU with 10 GiB free and 24 GiB free RAM, no model"]
fn expanded_pool_restore_v1() {
    let mut verified = 0;
    // The diagnostic returns after synchronization and writes a single u64.
    let code = unsafe { ffi::qw_test_expanded_pool_v1(&mut verified) };
    assert_eq!(code, 0, "expanded pool restore, verified={verified}");
    assert_eq!(verified, 2 * 7888 * MIB);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"pool_slots":4352, "pool_mib":7888, "leases_mib":[1536,2688], "restored_bytes":verified})
    );
}
