use super::{test_ops::env_path, *};
use crate::{bench_fixture::Fixture, gguf::Model};
use std::{path::Path, sync::Arc};

fn model_and_fixture() -> (Arc<Model>, Fixture) {
    let model = Arc::new(Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap());
    let fixture = Fixture::read(Path::new("tests/fixtures/fixture_4k.json")).unwrap();
    (model, fixture)
}

#[test]
#[ignore = "requires original GGUF shards, the frozen fixture and exclusive RTX Ada device"]
fn graph_matches_eager() {
    let (model, fixture) = model_and_fixture();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session = Session::load_decode(Arc::clone(&model), &weights, 4096, false).unwrap();
    for &id in &fixture.prompt_ids[..2050] {
        session.ingest(id).unwrap();
    }
    session.save_checkpoint().unwrap();
    session.set_eager(true).unwrap();
    let continuation = &fixture.prompt_ids[2050..2114];
    let expected: Vec<_> = continuation
        .iter()
        .map(|&id| {
            let (next, row) = session.step_logits_and_id(id).unwrap();
            (next, row.to_vec())
        })
        .collect();
    session.restore_checkpoint().unwrap();
    session.set_eager(false).unwrap();
    for (index, (&id, (next, row))) in continuation.iter().zip(&expected).enumerate() {
        let (actual, output) = session.step_logits_and_id(id).unwrap();
        assert_eq!(actual, *next, "argmax at {}", 2050 + index);
        assert!(
            output
                .iter()
                .zip(row)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "logits at {}",
            2050 + index
        );
    }
    assert_eq!(session.position(), 2114);
    session.restore_checkpoint().unwrap();
    session.simulate_cpu_stall();
    let (actual, output) = session.step_logits_and_id(continuation[0]).unwrap();
    assert_eq!(actual, expected[0].0);
    assert!(
        output
            .iter()
            .zip(&expected[0].1)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    println!(
        "64 eager/graph decode steps bitwise, QSA positions 2050–2113; graph-to-eager retry after CPU stall bitwise"
    );
}

#[test]
#[ignore = "requires original GGUF shards and exclusive RTX Ada device"]
fn graph_rebind_doorbells() {
    let (model, fixture) = model_and_fixture();
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session = Session::load_decode(Arc::clone(&model), &weights, 4096, false).unwrap();
    let ids = fixture.prompt_ids;
    for &id in &ids[..16] {
        session.ingest(id).unwrap();
    }
    session.save_checkpoint().unwrap();
    session.ingest(ids[16]).unwrap();
    let (id, logits) = session.step_logits_and_id(ids[17]).unwrap();
    let want = logits.to_vec();
    assert_eq!(session.last_misses(), 200);
    for detach in [false, true] {
        session.restore_checkpoint().unwrap();
        session.replace_doorbells(detach).unwrap();
        session.ingest(ids[16]).unwrap();
        let (actual, logits) = session.step_logits_and_id(ids[17]).unwrap();
        assert_eq!(actual, id);
        assert!(
            logits
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(session.last_misses(), 200);
    }
    println!("decode and ingest graphs recaptured after rebind and detach, old mappings freed");
}
