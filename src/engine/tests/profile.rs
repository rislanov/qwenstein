//! Private profiling workload. Keep the regression selectors and environment closed.
use super::{Session, gates::read};
use crate::{gguf::Model, runtime::adapt::snapshot_counts};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, io, path::PathBuf, sync::Arc, time::Instant};

fn digest(ids: &[u32]) -> String {
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

#[test]
#[ignore = "requires pinned model, private profile tape and exclusive GPU"]
fn profile_fixed() -> io::Result<()> {
    let tape = read("QWEN_TAPE")?;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let targets: Vec<u32> = serde_json::from_value(tape["targets"].clone())?;
    let warm: Vec<u32> = serde_json::from_value(tape.get("warm").cloned().unwrap_or(json!([])))?;
    let capacity: u32 = serde_json::from_value(tape["capacity"].clone())?;
    let steps: usize = env::var("QW19_STEPS").unwrap().parse().unwrap();
    let suffix: usize = env::var("QW19_SUFFIX").unwrap().parse().unwrap();
    let greedy = env::var_os("QW19_GREEDY").is_some();
    if capacity == 4096 {
        assert_eq!((steps, suffix), (0, 19));
        assert!(!cold.is_empty() && cold.len() + suffix < 4096);
    } else {
        assert!(matches!(capacity, 131_072 | 262_144));
        assert_eq!(cold.len(), capacity as usize - 4096);
        assert_eq!(targets.len(), 2048);
        assert!(matches!(steps, 32 | 128 | 512 | 2048));
        assert!(suffix == 0 || (steps == 2048 && suffix <= 1025));
    }
    assert_eq!(warm.len(), suffix);
    assert!(
        cold.iter()
            .chain(&targets)
            .chain(&warm)
            .all(|&id| id < 248_320)
    );
    let shard = |name| PathBuf::from(env::var_os(name).unwrap());
    let model = Arc::new(Model::open(shard("QWEN_SHARD1"), shard("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let mut session = Session::load_exact_fitted_server(Arc::clone(&model), &weights, capacity)?;
    let budget = session.budget()?;
    let geometry = session.geometry_receipt();
    assert_eq!(geometry["mode"], "fixed");
    assert_eq!(geometry["level"], "primary");
    assert_eq!(session.fitted_reserve(), Some([8, 16, 8]));
    assert!(budget.vram_free_bytes >= 700 * (1 << 20));
    session.with_active_workers(|s| {
        let clock = Instant::now();
        let mut next = s.prefill_prompt(&cold, || Ok(()))?;
        let prefill_s = clock.elapsed().as_secs_f64();
        let mut output = Vec::with_capacity(steps + 1);
        output.push(next);
        let mut misses = 0_u64;
        let mut windows = Vec::with_capacity(4);
        let clock = Instant::now();
        for (i, &id) in targets.iter().take(steps).enumerate() {
            next = s.step_greedy(if greedy { next } else { id })?;
            output.push(next);
            misses += u64::from(s.last_misses());
            if matches!(i + 1, 32 | 128 | 512 | 2048) {
                windows.push((i + 1, clock.elapsed().as_secs_f64(), misses));
            }
        }
        let decode_s = clock.elapsed().as_secs_f64();
        assert_eq!(s.position(), cold.len() + steps);
        // Both device reads synchronize. Obtain prefix counters via separate
        // truncated runs, never by inserting fences inside the timed decode.
        let (swaps, mapped) = s.fitted_activity()?;
        let routing = digest(&snapshot_counts(s.context.0.as_ptr())?);
        let migrations = format!("{:x}", Sha256::digest(s.adapt_journal().2.as_bytes()));
        let (warm_id, warm_s) = if suffix == 0 {
            (None, None)
        } else {
            s.save_checkpoint()?;
            let clock = Instant::now();
            let id = s.prefill_prompt_with_reuse(&warm, true, || Ok(()))?;
            (Some(id), Some(clock.elapsed().as_secs_f64()))
        };
        assert_eq!(s.position(), cold.len() + steps + suffix);
        let continuation = if let Some(id) = warm_id {
            let counts = digest(&snapshot_counts(s.context.0.as_ptr())?);
            let activity = s.fitted_activity()?;
            let logits = super::gates::greedy_hash(s.step_logits(id)?);
            Some((counts, activity, logits))
        } else {
            None
        };
        assert_eq!(s.recovery_attempts()?, (0, 0));
        println!("qw19 {}", json!({
            "capacity": capacity, "rows": cold.len(), "steps": steps, "suffix": suffix,
            "chunk": s.prefill_chunk_size(), "slots": budget.slots_per_pool,
            "expert_budget": budget.expert_budget_bytes, "geometry": geometry,
            "prefill_s": prefill_s, "decode_s": decode_s, "warm_s": warm_s,
            "windows": windows, "misses": misses, "swaps": swaps, "mapped": mapped,
            "output": digest(&output), "warm_id": warm_id, "routing": routing,
            "continuation": continuation, "migrations": migrations, "greedy": greedy, "retries": 0,
        }));
        Ok(())
    })
}
