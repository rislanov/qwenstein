#[test]
#[ignore = "requires original GGUF, warm NT4 opt-in and exclusive RTX Ada GPU"]
fn warm_prefill_nt_receipts_cover_boundaries() -> io::Result<()> {
    use crate::bench_fixture::Fixture;
    use serde_json::json;

    let model = Arc::new(Model::open(
        super::test_ops::env_path("QWEN_SHARD1"),
        super::test_ops::env_path("QWEN_SHARD2"),
    )?);
    let weights = unsafe { model.map_weights()? };
    let mut session =
        Session::load_server(Arc::clone(&model), &weights, 4096, false, None, false)?;
    assert!(
        session.generation()?.warm_prefill_nt4,
        "set warm NT4 opt-in"
    );
    let fixture = Fixture::read(Path::new("tests/fixtures/fixture_4k.json"))?;
    let (anchor, suffix) = fixture.prompt_ids.split_at(384);
    session.with_active_workers(|session| {
        session.prefill_prompt(anchor, || Ok(()))?;
        let cold = session.prefill_nt_receipt(0, anchor.len(), false).unwrap();
        assert_eq!(cold["actual_nt"], 16);
        assert_eq!(cold["reason"], "no-restored-prefix");
        session.save_checkpoint()?;
        for length in [63, 64, 65, 300, 511, 512, 513, 1024] {
            let prompt = [anchor, &suffix[..length]].concat();
            assert_eq!(
                session.restore_prompt_checkpoint(&prompt)?,
                Some(anchor.len())
            );
            session.prefill_prompt_with_reuse(&suffix[..length], true, || Ok(()))?;
            let receipt = session
                .prefill_nt_receipt(anchor.len(), length, true)
                .unwrap();
            let (threshold, reason) = match length {
                63 => (serde_json::Value::Null, "unbatched"),
                64..=512 => (json!(4), "restored-short-suffix"),
                _ => (json!(16), "outside-warm-range"),
            };
            assert_eq!(receipt["actual_nt"], threshold, "suffix {length}");
            assert_eq!(receipt["reason"], reason, "suffix {length}");
            assert_eq!(
                receipt["last_batch"],
                if length == 63 {
                    serde_json::Value::Null
                } else {
                    json!([anchor.len(), anchor.len() + length])
                }
            );
            assert_eq!(session.position(), anchor.len() + length);
            println!("warm nt {receipt}");
        }
        session.restore_checkpoint()?;
        session.prefill_prompt_with_reuse(&suffix[..300], false, || Ok(()))?;
        let no_reuse = session
            .prefill_nt_receipt(anchor.len(), 300, false)
            .unwrap();
        assert_eq!(no_reuse["actual_nt"], 16);
        assert_eq!(no_reuse["reason"], "no-restored-prefix");
        session.restore_checkpoint()?;
        let mut edited = [anchor, &suffix[..300]].concat();
        edited[0] = (edited[0] + 1) % VOCAB as u32;
        assert_eq!(session.restore_prompt_checkpoint(&edited)?, None);
        session.reset()?;
        session.prefill_prompt(&edited, || Ok(()))?;
        let cold = session.prefill_nt_receipt(0, edited.len(), false).unwrap();
        assert_eq!(cold["actual_nt"], 16);
        Ok(())
    })
}
