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
