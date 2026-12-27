#[test]
#[ignore = "requires original GGUF and exclusive Ada GPU"]
fn prefill_threshold_receipt() -> io::Result<()> {
    use crate::bench_fixture::Fixture;

    let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let fixture = Fixture::read(&path("QWEN_PREFILL_FIXTURE"))?;
    let ids = &fixture.prompt_ids;
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let profile = path("QWEN_PREFILL_PROFILE");
    let mut session =
        Session::load_server(model.clone(), &weights, 4096, false, Some(&profile), false)?;
    let expected: i32 = std::env::var("QWEN_EXPECT_NT")
        .expect("QWEN_EXPECT_NT")
        .parse()
        .expect("valid CPU threshold");
    let stock = std::env::var("QWENSTEIN_ENGINE_PREFILL_NT")
        .ok()
        .map_or(16, |value| {
            value.parse().expect("valid control CPU threshold")
        });
    session.with_active_workers(|session| {
        session.prefill_prompt(&ids[..300], || Ok(()))?;
        assert_eq!(last_prefill_nt(session), Some(stock));
        session.reset()?;
        let base = 256;
        for chunk in ids[..base].chunks(32) {
            session.prefill_short_suffix(chunk, false)?;
        }
        session.save_checkpoint()?;
        for length in [300, 63, 64, 65, 128, 511, 512, 513, 1024, 3584] {
            let suffix = ids.get(base..base + length).unwrap_or(&ids[..length]);
            let continuation = [&ids[..base], suffix].concat();
            assert_eq!(session.restore_prompt_checkpoint(&continuation)?, Some(base));
            let start = Instant::now();
            let first = session.prefill_prompt_with_reuse(suffix, true, || Ok(()))?;
            let prefill_ns = start.elapsed().as_nanos();
            let actual = last_prefill_nt(session);
            let wanted = match length {
                0..64 => None,
                64..=512 => Some(expected),
                _ => Some(stock),
            };
            assert_eq!(actual, wanted, "threshold on the warm {length}-ID suffix");
            let start = Instant::now();
            let next: Vec<_> = fixture.cold_output_ids[..32].iter()
                .map(|&id| session.step_greedy(id))
                .collect::<io::Result<_>>()?;
            println!("suffix {}", serde_json::json!({"rows":length,"case":"warm","nt":actual,
                "prefill_ns":prefill_ns,"next32_ns":start.elapsed().as_nanos(),"first":first,"next32":next}));
        }
        assert_eq!(session.restore_prompt_checkpoint(&ids[..base + 300])?, Some(base));
        let result = session.prefill_prompt_with_reuse(&ids[base..base + 300], true, || {
            Err(io::Error::new(io::ErrorKind::Interrupted, "cancel the verified suffix"))
        });
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert_eq!(session.position(), base);
        session.prefill_prompt(&ids[base..base + 300], || Ok(()))?;
        assert_eq!(last_prefill_nt(session), Some(stock), "request without reuse proof");
        Ok(())
    })
}

fn last_prefill_nt(session: &Session<'_>) -> Option<i32> {
    let prefill = session.generation.as_ref()?.committed_prefill.last()?;
    match prefill.call {
        PrefillCall::Batch { actual_nt, .. } => Some(actual_nt as i32),
        PrefillCall::Window { .. } => None,
    }
}

#[test]
#[ignore = "requires original GGUF and exclusive Ada GPU"]
fn prefill_cold_tail_threshold() -> io::Result<()> {
    use crate::bench_fixture::Fixture;
    let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let fixture = Fixture::read(&path("QWEN_PREFILL_FIXTURE"))?;
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let profile = path("QWEN_PREFILL_PROFILE");
    for (capacity, chunk) in [(6000, 4096), (16384, 8192)] {
        let mut session = Session::load_server(
            model.clone(),
            &weights,
            capacity,
            false,
            Some(&profile),
            false,
        )?;
        let ids: Vec<_> = fixture
            .prompt_ids
            .iter()
            .copied()
            .cycle()
            .take(chunk + 300)
            .collect();
        session.with_active_workers(|session| {
            session.prefill_prompt(&ids, || Ok(()))?;
            let generation = session.generation.as_ref().unwrap();
            let tail = generation.committed_prefill.last().unwrap();
            assert_eq!((tail.start, tail.end), (chunk, chunk + 300));
            assert_eq!(last_prefill_nt(session), Some(16));
            println!("cold tail capacity={capacity} base={chunk} rows=300 threshold=16");
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "requires original GGUF and exclusive Ada GPU"]
fn prefill_recovery_reuses_selected_threshold() -> io::Result<()> {
    use crate::bench_fixture::Fixture;
    use sha2::{Digest, Sha256};
    let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let fixture = Fixture::read(&path("QWEN_PREFILL_FIXTURE"))?;
    let ids = &fixture.prompt_ids;
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let profile = path("QWEN_PREFILL_PROFILE");
    let mut session =
        Session::load_server(model.clone(), &weights, 4096, false, Some(&profile), false)?;
    let anchor = 256;
    let prefill_end = anchor + 300;
    session.with_active_workers(|session| {
        session.prefill_prompt(&ids[..anchor], || Ok(()))?;
        session.save_checkpoint()?;
        let replay = |session: &mut Session<'_>, delayed| -> io::Result<Vec<u32>> {
            assert_eq!(
                session.restore_prompt_checkpoint(&ids[..prefill_end])?,
                Some(anchor)
            );
            session.prefill_prompt_with_reuse(&ids[anchor..prefill_end], true, || Ok(()))?;
            assert_eq!(last_prefill_nt(session), Some(4));
            if delayed {
                session.simulate_cpu_stall();
            }
            let logits = session.step_logits(ids[prefill_end])?;
            assert!(logits.iter().all(|x| x.is_finite()));
            Ok(logits.iter().map(|x| x.to_bits()).collect())
        };
        let expected = replay(session, false)?;
        let repeated = replay(session, false)?;
        assert!(
            expected == repeated,
            "duplicate warm request produced different logits"
        );
        let (late, failed) = session.recovery_attempts()?;
        assert_eq!(session.position(), prefill_end + 1);
        let recovered = replay(session, true)?;
        assert_eq!(session.recovery_attempts()?, (late + 1, failed));
        assert_eq!(session.position(), prefill_end + 1);
        assert!(
            expected == recovered,
            "CPU recovery replay changed the warm logits"
        );
        let mut fingerprint = Sha256::new();
        for bits in expected {
            fingerprint.update(bits.to_le_bytes());
        }
        println!("warm replay logits SHA-256 {:x}", fingerprint.finalize());
        Ok(())
    })
}

#[test]
#[ignore = "requires original GGUF and exclusive Ada GPU"]
fn prefill_fixed_tool_chain() -> io::Result<()> {
    use serde_json::{Value, json};
    let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let start = Instant::now();
    let tape: Value = serde_json::from_slice(&std::fs::read(path("QWEN_TOOLS_TAPE"))?)?;
    let capacity = tape["capacity"].as_u64().expect("context capacity") as u32;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let turns = tape["turns"].as_array().expect("eight tool receipts");
    assert!(matches!(capacity, 131072 | 262144));
    assert_eq!(turns.len(), 8);
    assert_eq!(cold.len() + 16384, capacity as usize);
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let profile = path("QWEN_PREFILL_PROFILE");
    let mut session = Session::load_server(
        model.clone(),
        &weights,
        capacity,
        false,
        Some(&profile),
        false,
    )?;
    let budget = session.budget()?;
    session.with_active_workers(|session| {
        let cold_start = Instant::now();
        session.prefill_prompt(&cold, || Ok(()))?;
        let cold_prefill_ns = cold_start.elapsed().as_nanos();
        let mut warm_start = None;
        let mut exact_prompt = cold;
        for (index, turn) in turns.iter().enumerate() {
            let assistant: Vec<u32> = serde_json::from_value(turn["assistant_ids"].clone())?;
            let new: Vec<u32> = serde_json::from_value(turn["new_ids"].clone())?;
            let before_decode = Instant::now();
            for &id in &assistant {
                session.step_greedy(id)?;
            }
            let scripted_decode_ns = before_decode.elapsed().as_nanos();
            let reused = session.position();
            exact_prompt.extend(assistant);
            assert_eq!(exact_prompt.len(), reused);
            exact_prompt.extend_from_slice(&new);
            let before_tool = Instant::now();
            warm_start.get_or_insert(before_tool);
            session.save_checkpoint()?;
            assert_eq!(session.restore_prompt_checkpoint(&exact_prompt)?, Some(reused));
            let first_chunk = session.generation()?.committed_prefill.len();
            let before_prefill = Instant::now();
            let first = session.prefill_prompt_with_reuse(&new, true, || Ok(()))?;
            let prefill_ns = before_prefill.elapsed().as_nanos();
            assert_eq!(session.position(), exact_prompt.len());
            let chunks: Vec<_> = session.generation()?.committed_prefill[first_chunk..].iter()
                .map(|chunk| (chunk.start, chunk.end, match chunk.call {
                    PrefillCall::Batch { actual_nt, .. } => Some(actual_nt),
                    PrefillCall::Window { .. } => None,
                }))
                .collect();
            println!("tool {}", json!({"turn":index+1, "reused":reused, "new_ids":new.len(),
                "chunks":chunks, "first":first,"scripted_decode_ns":scripted_decode_ns,
                "checkpoint_ns":(before_prefill - before_tool).as_nanos(),
                "prefill_ns":prefill_ns}));
        }
        println!("tool_episode {}", json!({"capacity":capacity,"cold_prefill_ns":cold_prefill_ns,
            "warm_ns":warm_start.unwrap().elapsed().as_nanos(),"total_ns":start.elapsed().as_nanos(),
            "slots_per_pool":budget.slots_per_pool,"expert_bytes":budget.expert_bytes,
            "position": session.position(),"recovery_attempts":session.recovery_attempts()?}));
        Ok(())
    })
}
