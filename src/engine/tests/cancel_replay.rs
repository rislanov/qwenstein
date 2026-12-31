/// Replay an interrupted prefill without consuming its prediction twice.
/// Every arm owns a fresh native context. The reference never enables RAM caching.
#[test]
#[ignore = "requires pinned GGUF and exclusive RTX Ada GPU for cancellation replay"]
fn cancelled_prompt_replay() -> io::Result<()> {
    let path = |key| std::path::PathBuf::from(std::env::var_os(key).expect(key));
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let fixture = crate::bench_fixture::Fixture::read(Path::new("tests/fixtures/fixture_4k.json"))?;
    for history in [false, true] {
        let run = |cache: bool, cancel: bool| {
            let mut session = Session::load_exact_fitted_server(model.clone(), &weights, 4096)?;
            if cache {
                session.configure_prompt_cache(1 << 30, true)?;
            } else {
                // Record placements for comparison without capturing or loading any points.
                session.generation()?.adapt.as_mut().unwrap().enable_cache();
            }
            session.with_active_workers(|s| {
                let ctx = s.context.0.as_ptr();
                let stage = prompt_cache::Staging::for_context(ctx, usize::MAX)?.unwrap();
                let state = |s: &Session<'_>| replay_state(s, &stage);
                if history {
                    let mut id = s.prefill_prompt(&fixture.prompt_ids[..256], || Ok(()))?;
                    for _ in 0..96 {
                        id = s.step_greedy(id)?;
                    }
                    s.save_checkpoint()?;
                    if cache {
                        s.publish_ram_answer(Some("a"))?;
                    }
                }
                let base = s.position();
                let before = history.then(|| state(s)).transpose()?;
                let suffix = &fixture.prompt_ids[256..1793];
                let mut logits = Vec::new();
                let mut first = s.with_prefill_routes(|s| {
                    s.prefill_chunk(suffix, false, |_, row| {
                        assert!(row.iter().all(|x| x.is_finite()));
                        logits.extend(row.iter().map(|x| x.to_bits()));
                        Ok(())
                    })
                })?;
                assert_eq!(logits.len(), VOCAB);
                s.capture_ram_point(CachePoint::Prompt)?;
                let prompt = s.generation()?.tokens.clone();
                // Compare the unanchored journal across all three schedules as well.
                let original = state(s)?;
                let mut predictions = vec![first];
                if cancel {
                    for count in [1, 7, 33] {
                        let mut id = first;
                        for _ in 0..count {
                            id = s.step_greedy(id)?;
                        }
                        s.rollback_chat(
                            base,
                            Some((prompt.len(), first)),
                            [0; 2],
                            Some("a".into()),
                        )?;
                        assert_eq!(s.position(), base);
                        assert!(
                            history.then(|| state(s)).transpose()? == before,
                            "rollback changed the committed state"
                        );
                        let hit = s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))?;
                        assert_eq!(hit, Some(first));
                        first = hit.unwrap();
                        assert_eq!(s.position(), prompt.len());
                    }
                } else {
                    // A RAM load installs a recovery anchor at the prompt. Save at
                    // that same cursor in both references to compare journal deltas.
                    s.save_checkpoint()?;
                }
                let pre = state(s)?;
                assert_eq!(pre.4.0, 0, "no migrations after the new anchor");
                assert_eq!(original.5, pre.5, "complete migration history and policy");
                if cancel {
                    // An incomplete snapshot must fail closed, restoring the previous
                    // frontier before any future prefill writes to resident history.
                    s.rollback_chat(base, Some((prompt.len(), first)), [0; 2], Some("a".into()))?;
                    s.damage_retry_for_test();
                    assert!(
                        s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))
                            .is_err()
                    );
                    assert_eq!(s.position(), base);
                    assert!(history.then(|| state(s)).transpose()? == before);
                    assert_eq!(
                        s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))?,
                        None
                    );
                    let again = s.prefill_http_prompt(suffix, history, false, [0; 2], || Ok(()))?;
                    assert_eq!(first, again);
                    s.rollback_chat(base, Some((prompt.len(), again)), [0; 2], Some("a".into()))?;
                    first = s
                        .restore_cancelled_prompt(&prompt, [0; 2], Some("a"))?
                        .unwrap();
                    assert_eq!(first, again);
                    assert!(state(s)? == pre);
                }
                let mut routes = Vec::new();
                let mut receipt = ptr::null();
                status(
                    unsafe { ffi::qw_set_route_capture(ctx, 1, &mut receipt) },
                    "capture retry routes",
                )?;
                assert!(!receipt.is_null());
                for _ in 0..8 {
                    let (id, row) = s.step_logits_and_id(first)?;
                    assert!(row.iter().all(|x| x.is_finite()));
                    logits.extend(row.iter().map(|x| x.to_bits()));
                    routes.push(unsafe { receipt.cast::<[u8; ROUTE_BYTES]>().read_volatile() });
                    predictions.push(id);
                    first = id;
                }
                s.save_checkpoint()?;
                let committed = state(s)?;
                // Native windows and batched prefill reject route capture.
                status(
                    unsafe { ffi::qw_set_route_capture(ctx, 0, &mut receipt) },
                    "stop capturing retry routes",
                )?;
                let follow = s.prefill_prompt_with_reuse(&[220, 221, 222], true, || Ok(()))?;
                predictions.push(follow);
                Ok((
                    predictions,
                    logits,
                    routes,
                    pre,
                    committed,
                    state(s)?,
                    original,
                ))
            })
        };
        let control = run(true, false)?;
        for actual in [run(true, true)?, run(false, false)?] {
            assert_eq!(control.0, actual.0);
            assert!(control.1 == actual.1, "full prefill and decode logits");
            assert!(control.2 == actual.2, "expert routes");
            for (phase, a, b) in [
                ("unanchored", &control.6, &actual.6),
                ("prefill", &control.3, &actual.3),
                ("commit", &control.4, &actual.4),
                ("follow", &control.5, &actual.5),
            ] {
                assert!(a.0 == b.0, "{phase}: tokens");
                assert_eq!(a.1, b.1, "{phase}: KV and index");
                assert_eq!(a.2, b.2, "{phase}: recurrent and cursor");
                assert!(a.3 == b.3, "{phase}: route counts");
                assert_eq!(a.4, b.4, "{phase}: journal");
                assert_eq!(a.5, b.5, "{phase}: adaptive policy and placement");
            }
        }
        eprintln!("cancel replay history={history} rows=9 exact");
    }
    Ok(())
}

#[test]
#[ignore = "requires pinned GGUF and exclusive RTX Ada GPU for retry rollback faults"]
fn cancelled_prompt_rollback_faults() -> io::Result<()> {
    let path = |key| std::path::PathBuf::from(std::env::var_os(key).expect(key));
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let fixture = crate::bench_fixture::Fixture::read(Path::new("tests/fixtures/fixture_4k.json"))?;
    let mut session = Session::load_exact_fitted_server(model.clone(), &weights, 4096)?;
    session.configure_prompt_cache(1 << 30, true)?;
    session.with_active_workers(|s| {
        let ctx = s.context.0.as_ptr();
        let stage = prompt_cache::Staging::for_context(ctx, usize::MAX)?.unwrap();
        let first = s.prefill_prompt(&fixture.prompt_ids[..256], || Ok(()))?;
        s.step_greedy(first)?;
        s.save_checkpoint()?;
        s.publish_ram_answer(Some("a"))?;
        let base = s.position();
        let committed = replay_state(s, &stage)?;
        let suffix = &fixture.prompt_ids[256..1793];
        let mut prompt = committed.0.clone();
        prompt.extend_from_slice(suffix);
        let follow = |s: &mut Session<'_>| -> io::Result<_> {
            let id = s.prefill_prompt_with_reuse(&[220, 221, 222], true, || Ok(()))?;
            let next = s.step_greedy(id)?;
            Ok((id, next, replay_state(s, &stage)?))
        };
        let expected = follow(s)?;
        s.restore_checkpoint()?;
        let check = |s: &mut Session<'_>| -> io::Result<()> {
            assert_eq!(s.position(), base);
            assert_eq!(s.generation()?.saved, Some(base));
            // The native staging save also checks the host cursor and dirty flag.
            assert!(replay_state(s, &stage)? == committed);
            assert_eq!(s.restore_prompt_checkpoint(&prompt)?, Some(base));
            assert!(follow(s)? == expected);
            s.restore_checkpoint()?;
            assert!(replay_state(s, &stage)? == committed);
            Ok(())
        };
        let cancel = |s: &mut Session<'_>, id| {
            s.rollback_chat(base, Some((prompt.len(), id)), [0; 2], Some("a".into()))
        };
        let prepare = |s: &mut Session<'_>| -> io::Result<u32> {
            let id = s.prefill_http_prompt(suffix, true, false, [0; 2], || Ok(()))?;
            s.step_greedy(id)?;
            cancel(s, id)?;
            assert!(replay_state(s, &stage)? == committed);
            Ok(id)
        };
        let retry = |s: &mut Session<'_>| -> io::Result<u32> {
            let id = prepare(s)?;
            assert_eq!(
                s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))?,
                Some(id)
            );
            s.step_greedy(id)?;
            Ok(id)
        };
        let arm = |s: &Session<'_>| s.fail_next_cuda_allocation(TestCudaAllocation::Checkpoint);
        let oom = |error: io::Error| assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);

        // RESET during a second cancellation must restore the committed frontier.
        let id = retry(s)?;
        arm(s)?;
        oom(cancel(s, id).unwrap_err());
        check(s)?;

        // A failed save after a retry must permit the same rollback as HTTP finish.
        retry(s)?;
        arm(s)?;
        oom(s.save_checkpoint().unwrap_err());
        s.rollback_chat(base, None, [0; 2], None)?;
        check(s)?;

        prepare(s)?;
        arm(s)?;
        oom(s
            .restore_cancelled_prompt(&prompt, [0; 2], Some("a"))
            .unwrap_err());
        check(s)?;

        // Native RESTORE reports the recovered error. RAM staging handles its
        // internal restore retry itself, with no repeat of adaptive playback.
        s.step_greedy(first)?;
        arm(s)?;
        oom(s.restore_checkpoint().unwrap_err());
        check(s)?;
        let state = stage.save(ctx, base)?;
        arm(s)?;
        stage.load(ctx, base, &state)?;
        check(s)?;

        // Both the tentative snapshot and the recovery point fail validation.
        prepare(s)?;
        s.damage_retry_for_test();
        let cache = s.generation()?.ram_cache.as_mut().unwrap();
        cache
            .live
            .iter_mut()
            .find(|p| p.position == base)
            .unwrap()
            .state
            .pop();
        assert!(
            s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))
                .is_err()
        );
        assert_eq!(s.position(), 0);
        assert_eq!(s.generation()?.saved, None);
        assert!(s.generation()?.ram_cache.as_ref().unwrap().live.is_empty());
        assert_eq!(
            s.restore_cancelled_prompt(&prompt, [0; 2], Some("a"))?,
            None
        );
        assert_eq!(
            s.prefill_prompt(&fixture.prompt_ids[..256], || Ok(()))?,
            first
        );
        Ok(())
    })
}

/// Compare independent native contexts on the real batched HTTP schedule.
#[test]
#[ignore = "requires pinned GGUF and exclusive RTX Ada GPU for multi-chunk replay"]
fn cancelled_multichunk_replay() -> io::Result<()> {
    let path = |key| std::path::PathBuf::from(std::env::var_os(key).expect(key));
    let model = Arc::new(Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let fixture = crate::bench_fixture::Fixture::read(Path::new("tests/fixtures/fixture_4k.json"))?;
    let suffix: Vec<_> = fixture
        .prompt_ids
        .iter()
        .copied()
        .cycle()
        .take(32_768 + 1537)
        .collect();
    let owner = Some("multi");
    let cuts = [0; 2];
    for capacity in [65_536, 131_072] {
        for history in [false, true] {
            let run = |cache: bool, cancels: &[usize]| {
                let mut session =
                    Session::load_exact_fitted_server(model.clone(), &weights, capacity)?;
                if cache {
                    session.configure_prompt_cache(1 << 30, true)?;
                } else {
                    // Record placements without enabling prompt checkpoints.
                    session.generation()?.adapt.as_mut().unwrap().enable_cache();
                }
                session.with_active_workers(|s| {
                    let ctx = s.context.0.as_ptr();
                    let stage = prompt_cache::Staging::for_context(ctx, usize::MAX)?.unwrap();
                    let state = |s: &Session<'_>| replay_state(s, &stage);
                    let chunk = s.prefill_chunk_size();
                    assert_eq!(suffix.len() % chunk, 1537);
                    eprintln!("{capacity} {history} {chunk} {cache} {cancels:?}");
                    if history {
                        let mut id = s.prefill_prompt(&fixture.prompt_ids[..256], || Ok(()))?;
                        for _ in 0..96 {
                            id = s.step_greedy(id)?;
                        }
                        s.save_checkpoint()?;
                        if cache {
                            s.publish_ram_answer(owner)?;
                        }
                    }
                    let base = s.position();
                    let before = history.then(|| state(s)).transpose()?;
                    let original =
                        s.prefill_http_prompt(&suffix, history, false, cuts, || Ok(()))?;
                    let prompt = s.generation()?.tokens.clone();
                    let unanchored = state(s)?;
                    let mut first = original;
                    for &steps in cancels {
                        let mut id = first;
                        for _ in 0..steps {
                            id = s.step_greedy(id)?;
                        }
                        s.rollback_chat(
                            base,
                            Some((prompt.len(), first)),
                            cuts,
                            owner.map(str::to_owned),
                        )?;
                        assert_eq!(s.position(), base);
                        assert!(
                            history.then(|| state(s)).transpose()? == before,
                            "committed base"
                        );
                        first = s
                            .restore_cancelled_prompt(&prompt, cuts, owner)?
                            .expect("exact retry");
                        assert_eq!(first, original);
                        assert!(s.generation()?.tokens == prompt);
                    }
                    if cancels.is_empty() {
                        // A RAM load installs a recovery anchor here in both retry arms.
                        s.save_checkpoint()?;
                    }
                    let restored = state(s)?;
                    assert_eq!(restored.5, unanchored.5, "adaptive migration history");
                    // Only decode rows are sampled. Every row in a retry arm is produced
                    // after the last restore, starting with the saved prediction as input.
                    let decode = |s: &mut Session<'_>, first: u32| -> io::Result<_> {
                        let start = s.position();
                        let mut ids = vec![first];
                        let mut rows = Vec::new();
                        for _ in 0..4 {
                            let (id, row) = s.step_logits_and_id(*ids.last().unwrap())?;
                            assert_eq!(row.len(), VOCAB);
                            assert!(row.iter().all(|x| x.is_finite()));
                            rows.extend(row.iter().map(|x| x.to_bits()));
                            ids.push(id);
                        }
                        assert_eq!(&s.generation()?.tokens[start..], &ids[..4]);
                        s.save_checkpoint()?;
                        if cache {
                            s.publish_ram_answer(owner)?;
                        }
                        let committed = state(s)?;
                        let follow =
                            s.prefill_prompt_with_reuse(&[220, 221, 222], true, || Ok(()))?;
                        let next = state(s)?;
                        s.restore_checkpoint()?;
                        assert!(state(s)? == committed, "follow-up rollback");
                        Ok((ids, rows, committed, follow, next))
                    };
                    let answer = decode(s, first)?;
                    // New Chunk points are captured only on non-reused prefills.
                    let edit = if cache && !history {
                        let mut changed = prompt.clone();
                        let last = changed.last_mut().unwrap();
                        *last = if *last == 220 { 221 } else { 220 };
                        let chunks: Vec<_> = s
                            .generation()?
                            .ram_cache
                            .as_ref()
                            .unwrap()
                            .live
                            .iter()
                            .filter(|p| p.kind == CachePoint::Chunk(cuts))
                            .map(|p| p.position)
                            .collect();
                        assert_eq!(chunks, [16_384, 32_768]);
                        assert_eq!(
                            s.restore_ram_prompt(&changed, cuts, owner)?,
                            Some((32_768, true, "ram-active"))
                        );
                        assert_eq!(s.position(), 32_768);
                        let anchor = state(s)?;
                        let prediction =
                            s.prefill_http_prompt(&changed[32_768..], false, false, cuts, || {
                                Ok(())
                            })?;
                        assert!(s.generation()?.tokens == changed);
                        Some((anchor, state(s)?, decode(s, prediction)?))
                    } else {
                        None
                    };
                    Ok((original, unanchored, restored, answer, edit))
                })
            };
            let control = run(true, &[])?;
            for (cache, cancels) in [
                (false, &[][..]),
                (true, &[1][..]),
                (true, &[1, 0, 7, 33][..]),
            ] {
                let actual = run(cache, cancels)?;
                assert_eq!(control.0, actual.0, "first prefill prediction");
                assert!(control.1 == actual.1, "unanchored prefill");
                assert!(control.2 == actual.2, "restored prompt");
                assert_eq!(control.3.0, actual.3.0, "decode IDs");
                assert!(control.3.1 == actual.3.1, "full decode logits");
                assert!(control.3.2 == actual.3.2, "commit");
                assert_eq!(control.3.3, actual.3.3, "follow-up ID");
                assert!(control.3.4 == actual.3.4, "follow-up state");
                if cache {
                    assert!(
                        control.4 == actual.4,
                        "chunk restore and edited continuation"
                    );
                }
            }
        }
    }
    Ok(())
}
