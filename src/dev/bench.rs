use super::{
    Session, cpu_rows::RowMode, engine::phase_profile::PHASES, placement::Placement, plan::BLOCKS,
};
use crate::{
    bench_fixture::{CAPACITY, Fixture},
    gguf::Model,
};
use serde_json::{Map, Value, json};
use std::{ffi::OsString, fs, io, path::Path, sync::Arc, time::Instant};

const LONG_CHUNK: usize = 4096;
const LONG_DECODE: usize = 64;
const LONG_CAPACITY: u32 = (LONG_SEQUENCES.len() * LONG_CHUNK + LONG_DECODE) as u32;
const LONG_SEQUENCES: [(&str, usize); 4] =
    [("code", 0), ("mixed4k", 0), ("code", 1), ("mixed4k", 1)];
const PREFILL_DEPTHS: [u32; 4] = [0, 32_768, 65_536, 131_072];
const PREFILL_SEQUENCES: [(&str, usize); 2] = [("code", 0), ("mixed4k", 0)];
const PREFILL_SAMPLE: u32 = (PREFILL_SEQUENCES.len() * LONG_CHUNK) as u32;
const PREFILL_CAPACITY: u32 = PREFILL_DEPTHS[3] + PREFILL_SAMPLE;

pub fn run(args: &[OsString]) -> io::Result<()> {
    let [shard_a, shard_b, fixture, flags @ ..] = args else {
        return Err(invalid("bench requires two shards and a fixture"));
    };
    let mut flags = flags;
    let mut teacher_forced = false;
    let mut profiling = false;
    let mut repeats = None;
    let mut profile_file = None;
    let mut cpu_vnni = false;
    let mut workers = None;
    let mut adapt = None;
    let mut synthetic_depth = None;
    let mut prefill_depths = Vec::new();
    let mut prefill_sample = None;
    let mut capacity = None;
    let mut heldout_routes = None;
    let mut long_prefill = false;
    let mut soak = false;
    let mut soak_directory = None;
    let mut corpus_file = None;
    let mut window_suffix = false;
    while let [flag, remaining @ ..] = flags {
        flags = match flag.to_str() {
            Some("--teacher-forced") if !teacher_forced => {
                teacher_forced = true;
                remaining
            }
            Some("--profile") if !profiling => {
                profiling = true;
                remaining
            }
            Some("--long-prefill") if !long_prefill => {
                long_prefill = true;
                remaining
            }
            Some("--soak") if !soak => {
                soak = true;
                remaining
            }
            Some("--soak-dir") if soak_directory.is_none() => {
                let [path, rest @ ..] = remaining else {
                    return Err(invalid("--soak-dir requires a path"));
                };
                if path.is_empty() || path.to_string_lossy().starts_with("--") {
                    return Err(invalid("--soak-dir requires a path"));
                }
                soak_directory = Some(Path::new(path));
                rest
            }
            Some("--corpus") if corpus_file.is_none() => {
                let [path, rest @ ..] = remaining else {
                    return Err(invalid("--corpus requires a path"));
                };
                if path.is_empty() || path.to_string_lossy().starts_with("--") {
                    return Err(invalid("--corpus requires a path"));
                }
                corpus_file = Some(Path::new(path));
                rest
            }
            Some("--window-suffix") if !window_suffix => {
                window_suffix = true;
                remaining
            }
            Some("--cpu-workers") if workers.is_none() => {
                let [value, rest @ ..] = remaining else {
                    return Err(invalid("--cpu-workers expects auto or a positive integer"));
                };
                workers = Some(super::worker_limit(value.to_str().unwrap_or_default())?);
                rest
            }
            Some("--cpu-vnni") if !cpu_vnni => {
                cpu_vnni = true;
                remaining
            }
            Some("--adapt") if adapt.is_none() => {
                let [value, rest @ ..] = remaining else {
                    return Err(invalid("--adapt expects 0 or 1"));
                };
                adapt = match value.to_str() {
                    Some("0") => Some(false),
                    Some("1") => Some(true),
                    _ => return Err(invalid("--adapt expects 0 or 1")),
                };
                rest
            }
            Some("--repeats") if repeats.is_none() => {
                let [count, rest @ ..] = remaining else {
                    return Err(invalid("--repeats requires a positive integer"));
                };
                repeats = count.to_str().and_then(|s| s.parse::<u32>().ok());
                if repeats.is_none_or(|count| count == 0) {
                    return Err(invalid("--repeats requires a positive integer"));
                }
                rest
            }
            Some("--profile-file") if profile_file.is_none() => {
                let [path, rest @ ..] = remaining else {
                    return Err(invalid("--profile-file requires a path"));
                };
                if path.is_empty() || path.to_string_lossy().starts_with("--") {
                    return Err(invalid("--profile-file requires a path"));
                }
                profile_file = Some(path.as_os_str());
                rest
            }
            Some("--synthetic-depth" | "--capacity" | "--synthetic-prefill-at" | "--chunk") => {
                let [value, rest @ ..] = remaining else {
                    return Err(invalid("synthetic context options require a position"));
                };
                let position = value
                    .to_str()
                    .and_then(|s| s.parse::<u32>().ok())
                    .ok_or_else(|| invalid("invalid synthetic context position"))?;
                let previous = match flag.to_str() {
                    Some("--synthetic-depth") => synthetic_depth.replace(position),
                    Some("--capacity") => capacity.replace(position),
                    Some("--chunk") => prefill_sample.replace(position),
                    _ => {
                        prefill_depths.push(position);
                        None
                    }
                };
                if previous.is_some() {
                    return Err(invalid("repeated synthetic context option"));
                }
                rest
            }
            Some("--heldout-routes") if heldout_routes.is_none() => {
                let [path, rest @ ..] = remaining else {
                    return Err(invalid("--heldout-routes requires a QWRT path"));
                };
                if path.is_empty() || path.to_string_lossy().starts_with("--") {
                    return Err(invalid("--heldout-routes requires a QWRT path"));
                }
                heldout_routes = Some(Path::new(path));
                rest
            }
            _ => return Err(invalid("invalid or repeated bench option")),
        };
    }
    if window_suffix
        && (synthetic_depth.is_some()
            || profiling
            || adapt.unwrap_or(false)
            || Session::eager_requested())
    {
        return Err(invalid("--window-suffix requires a static graph run"));
    }
    let soak_inputs = if soak {
        let corpus = corpus_file.ok_or_else(|| invalid("--soak requires --corpus"))?;
        let directory = soak_directory.ok_or_else(|| invalid("--soak requires --soak-dir"))?;
        if long_prefill
            || window_suffix
            || !prefill_depths.is_empty()
            || prefill_sample.is_some()
            || synthetic_depth.is_some()
            || capacity.is_some()
            || heldout_routes.is_some()
            || teacher_forced
            || profiling
            || cpu_vnni
            || repeats.is_some()
            || Session::eager_requested()
        {
            return Err(invalid("--soak requires one 4K graph run"));
        }
        Some((read_corpus_chunks(corpus, &LONG_SEQUENCES)?, directory))
    } else {
        if soak_directory.is_some() {
            return Err(invalid("--soak-dir requires --soak"));
        }
        None
    };
    let synthetic_chunks = if !prefill_depths.is_empty() || prefill_sample.is_some() {
        if !matches!(prefill_depths.as_slice(), [depth] if PREFILL_DEPTHS.contains(depth))
            && prefill_depths != PREFILL_DEPTHS
        {
            return Err(invalid(
                "synthetic prefill requires one depth or the ordered curve 0/32K/64K/128K",
            ));
        }
        if prefill_sample != Some(PREFILL_SAMPLE)
            || long_prefill
            || window_suffix
            || synthetic_depth.is_some()
            || capacity.is_some()
            || heldout_routes.is_some()
            || teacher_forced
            || profiling
            || cpu_vnni
            || adapt.unwrap_or(false)
            || Session::eager_requested()
            || repeats.is_some_and(|n| n != 1)
        {
            return Err(invalid(
                "synthetic prefill requires one static run with --chunk 8192",
            ));
        }
        let corpus = corpus_file.ok_or_else(|| invalid("synthetic prefill requires --corpus"))?;
        capacity = Some(PREFILL_CAPACITY);
        Some(read_corpus_chunks(corpus, &PREFILL_SEQUENCES)?)
    } else {
        None
    };
    let long_chunks = if long_prefill {
        let path = corpus_file
            .ok_or_else(|| invalid("long prefill requires code and mixed4k corpus sequences"))?;
        if window_suffix
            || synthetic_depth.is_some()
            || heldout_routes.is_some()
            || teacher_forced
            || profiling
            || cpu_vnni
            || adapt.unwrap_or(false)
            || Session::eager_requested()
            || repeats.is_some_and(|n| n != 1)
            || capacity.is_some_and(|n| n != LONG_CAPACITY)
        {
            return Err(invalid(
                "long prefill requires one static run at capacity 16448",
            ));
        }
        capacity = Some(LONG_CAPACITY);
        Some(read_corpus_chunks(path, &LONG_SEQUENCES)?)
    } else {
        if corpus_file.is_some() && synthetic_chunks.is_none() && soak_inputs.is_none() {
            return Err(invalid(
                "--corpus requires --long-prefill, --synthetic-prefill-at or --soak",
            ));
        }
        None
    };
    if let Some(depth) = synthetic_depth {
        if ![16_384, 65_536, 131_072, 262_144].contains(&depth)
            || capacity != Some(depth + 4096)
            || cpu_vnni
            || adapt.unwrap_or(false)
            || profiling
            || repeats.is_some_and(|n| n != 1)
        {
            return Err(invalid(
                "synthetic depth requires 16K/64K/128K/256K, capacity=depth+4096 and the static single-run graph profile",
            ));
        }
    } else if !long_prefill
        && synthetic_chunks.is_none()
        && (capacity.is_some() || heldout_routes.is_some())
    {
        return Err(invalid(
            "--capacity and --heldout-routes require --synthetic-depth",
        ));
    }
    let synthetic = synthetic_depth
        .map(|depth| {
            heldout_routes
                .map(|path| (depth, path))
                .ok_or_else(|| invalid("--synthetic-depth requires --heldout-routes FILE"))
        })
        .transpose()?;
    let fixture = Fixture::read(fixture.as_ref())?;
    let placement = Placement::profile(profile_file.map(Path::new))?;
    let load_start = Instant::now();
    let model = Arc::new(Model::open(shard_a, shard_b)?);
    super::configure_cpu_workers(workers.flatten())?;
    let weights = unsafe { model.map_weights()? };
    let eager = profiling || (synthetic_depth.is_none() && Session::eager_requested());
    let window_suffix = !long_prefill && synthetic_depth.is_none() && synthetic_chunks.is_none();
    let mut session = if window_suffix || synthetic_chunks.is_some() {
        Session::load_server(
            Arc::clone(&model),
            &weights,
            capacity.unwrap_or(CAPACITY as u32),
            eager,
            profile_file.map(Path::new),
            adapt.unwrap_or(false),
        )?
    } else {
        Session::load_selected(
            Arc::clone(&model),
            &weights,
            capacity.unwrap_or(CAPACITY as u32),
            eager,
            &placement,
            adapt.unwrap_or(false),
        )?
    };
    if cpu_vnni {
        session.set_cpu_rows(RowMode::Vnni)?;
    }
    let load_s = load_start.elapsed().as_secs_f64();
    if let Some((corpus, directory)) = soak_inputs {
        let mut report = super::soak::run(&mut session, &fixture, &corpus, directory)?;
        report["load_s"] = json!(load_s);
        report["profile"] = json!(placement.name);
        println!("{report}");
        return if report["memory_pass"].as_bool() == Some(true) {
            Ok(())
        } else {
            Err(io::Error::other(
                "soak private memory growth or free VRAM loss exceeded 16 MiB",
            ))
        };
    }
    if let Some(chunks) = synthetic_chunks {
        let mut report = session.with_active_workers(|session| {
            synthetic_prefill_curve(session, &fixture, &prefill_depths, &chunks)
        })?;
        report["load_s"] = json!(load_s);
        report["profile"] = json!(placement.name);
        println!("{report}");
        return Ok(());
    }
    if let Some(chunks) = long_chunks {
        let vram_free_before = session.budget()?.vram_free_bytes / (1024 * 1024);
        eprintln!("bench long prefill free before first chunk: {vram_free_before} MiB");
        let mut report =
            session.with_active_workers(|session| long_prefill_bench(session, &chunks))?;
        let budget = session.budget()?;
        report["load_s"] = json!(load_s);
        report["profile"] = json!(placement.name);
        report["slots_per_pool"] = json!(budget.slots_per_pool);
        report["vram_free_before_mib"] = json!(vram_free_before);
        report["vram_free_mib"] = json!(budget.vram_free_bytes / (1024 * 1024));
        println!("{report}");
        return Ok(());
    }
    if let Some((depth, heldout)) = synthetic {
        let budget = session.budget()?;
        let (h_model, loss) = fs::read(heldout)
            .and_then(|routes| placement.modeled_hits(&routes, budget.expert_budget_bytes))
            .map_err(|error| {
                io::Error::new(error.kind(), format!("{}: {error}", heldout.display()))
            })?;
        let report = session
            .with_active_workers(|session| synthetic_depth_bench(session, &fixture, depth))?;
        let mut report = report;
        report["h_model"] = json!(h_model);
        report["modeled_hit_rate_loss"] = json!(loss);
        report["slots_per_pool"] = json!(budget.slots_per_pool);
        report["vram_free_mib"] = json!(session.budget()?.vram_free_bytes / (1024 * 1024));
        report["load_s"] = json!(load_s);
        report["elapsed_s"] = json!(load_start.elapsed().as_secs_f64());
        report["capacity"] = json!(capacity.unwrap());
        report["profile"] = json!(placement.name);
        report["heldout_routes"] = json!(heldout);
        println!("{report}");
        return Ok(());
    }
    let repeats = repeats.unwrap_or(1);
    let mut raw = Vec::new();
    for repeat in 0..repeats {
        let sample = session.with_active_workers(|session| {
            scenario(session, &fixture, teacher_forced, profiling, window_suffix)
        })?;
        eprintln!(
            "bench {}/{} decode_tps={:.3} prefill_s={:.3} warm_ttft_s={:.3}",
            repeat + 1,
            repeats,
            sample["decode_tps"].as_f64().unwrap(),
            sample["prefill_s"].as_f64().unwrap(),
            sample["warm_ttft_s"].as_f64().unwrap()
        );
        raw.push(sample);
    }
    let phases: Map<String, Value> = if profiling {
        PHASES
            .into_iter()
            .map(|phase| {
                let samples = raw
                    .iter()
                    .map(|sample| sample["phases_ms"][phase].as_f64().unwrap())
                    .collect();
                (phase.into(), json!(median(samples)))
            })
            .collect()
    } else {
        Map::new()
    };
    let (sol_ms, sol_ratio, sol_reference) = if profiling {
        super::sol::report(placement.counts(), CAPACITY, 1, &phases)
    } else {
        (Value::Null, json!({}), Value::Null)
    };
    let (token_timeouts, cpu_failures) = session.recovery_attempts()?;
    let budget = session.budget()?;
    let mut report = json!({
        "engine": "qwenstein", "status": "complete", "ctx": CAPACITY, "k": 1,
        "capacity": CAPACITY, "mode": if teacher_forced { "teacher-forced" } else { "live-greedy" },
        "profile": placement.name, "execution": if eager { "eager" } else { "graph" },
        "adapt": adapt.unwrap_or(false),
        "window_suffix": window_suffix,
        "profiling": profiling,
        "repeats": repeats,
        "token_timeouts": token_timeouts,
        "cpu_failures": cpu_failures,
        "warmup_tokens": 512, "prompt_tokens": fixture.prompt_ids.len(),
        "cold_decode_steps": fixture.cold_output_ids.len() - 1,
        "warm_suffix_tokens": fixture.warm_suffix_ids.len(),
        "warm_output_tokens": fixture.warm_output_ids.len(),
        "load_s": load_s,
        "phases_ms": phases, "sol_ms": sol_ms, "sol_ratio": sol_ratio,
        "sol_reference": sol_reference,
        "slots_per_pool": budget.slots_per_pool,
        "vram_free_mib": budget.vram_free_bytes / (1024 * 1024),
    });
    for key in [
        "warmup_s",
        "prefill_s",
        "cold_decode_s",
        "cold_committed_decode_tokens_s",
        "cold_checkpoint_save_s",
        "warm_decode_s",
        "decode_tps",
        "prefill_tps",
        "cold_ttft_s",
        "warm_ttft_s",
        "hit_rate",
        "n_miss_per_tok",
        "cold_matches",
        "warm_matches",
    ] {
        report[key] = json!(median(
            raw.iter()
                .map(|sample| sample[key].as_f64().unwrap())
                .collect()
        ));
    }
    for key in ["cpu_us_per_token", "cpu_us_per_miss"] {
        let samples = raw
            .iter()
            .filter_map(|sample| sample[key].as_f64())
            .collect::<Vec<_>>();
        report[key] = if samples.is_empty() {
            Value::Null
        } else {
            json!(median(samples))
        };
    }
    report["hit_rate_by_layer"] = json!(
        (0..BLOCKS)
            .map(|layer| {
                median(
                    raw.iter()
                        .map(|sample| sample["hit_rate_by_layer"][layer].as_f64().unwrap())
                        .collect(),
                )
            })
            .collect::<Vec<_>>()
    );
    report["samples"] = Value::Array(raw);
    println!("{report}");
    Ok(())
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_unstable_by(f64::total_cmp);
    0.5 * (samples[(samples.len() - 1) / 2] + samples[samples.len() / 2])
}

fn read_corpus_chunks(path: &Path, sequences: &[(&str, usize)]) -> io::Result<Vec<Vec<u32>>> {
    let corpus: Value = serde_json::from_slice(&fs::read(path)?)?;
    sequences
        .iter()
        .map(|&(name, index)| {
            let rows = corpus["sets"][name][index]
                .as_array()
                .filter(|rows| rows.len() == LONG_CHUNK)
                .ok_or_else(|| {
                    invalid(&format!(
                        "corpus sequence {name}/{index} must contain 4096 tokens"
                    ))
                })?;
            rows.iter()
                .map(|id| {
                    id.as_u64()
                        .filter(|&id| id < crate::embedding::VOCAB as u64)
                        .map(|id| id as u32)
                        .ok_or_else(|| invalid("prefill corpus token out of range"))
                })
                .collect()
        })
        .collect()
}

fn synthetic_prefill_curve(
    session: &mut Session<'_>,
    fixture: &Fixture,
    depths: &[u32],
    chunks: &[Vec<u32>],
) -> io::Result<Value> {
    if !session.uses_prefill_jobs(LONG_CHUNK) || fixture.prompt_ids.len() != 3584 {
        return Err(invalid(
            "synthetic prefill requires the batched path and the 3584-token fixture",
        ));
    }
    let mut samples = Vec::with_capacity(depths.len());
    let mut timings = Vec::with_capacity(depths.len());
    let slots = session.budget()?.slots_per_pool;
    let joined = session.uses_prefill_jobs(PREFILL_SAMPLE as usize);
    let joined_ids = joined.then(|| chunks.concat());
    let inputs: &[Vec<u32>] = joined_ids.as_ref().map_or(chunks, std::slice::from_ref);
    for &depth in depths {
        let point = Instant::now();
        if depth != 0 {
            session.reset()?;
            session.prefill_chunk(&fixture.prompt_ids, false, |_, _| Ok(()))?;
            session.extend_synthetic_depth(depth)?;
        }
        if session.position() != depth as usize {
            return Err(io::Error::other(
                "incorrect synthetic prefill starting position",
            ));
        }
        let setup_s = point.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut first = 0;
        let mut position = depth as usize;
        for ids in inputs {
            first = session.prefill_chunk(ids, false, |_, _| Ok(()))?;
            position += ids.len();
            if session.position() != position {
                return Err(io::Error::other(
                    "synthetic prefill did not commit its chunk",
                ));
            }
        }
        let prefill_s = start.elapsed().as_secs_f64();
        let budget = session.budget()?;
        if budget.slots_per_pool != slots || budget.vram_free_bytes < 700 * 1024 * 1024 {
            return Err(io::Error::other(
                "synthetic prefill placement or VRAM reserve changed",
            ));
        }
        timings.push(prefill_s);
        samples.push(json!({
            "depth": depth, "prefill_s": prefill_s, "setup_s": setup_s,
            "point_s": point.elapsed().as_secs_f64(), "first_id": first,
            "committed_position": session.position(), "vram_free_bytes": budget.vram_free_bytes,
        }));
        eprintln!(
            "bench synthetic prefill depth={depth} setup_s={setup_s:.3} prefill_s={prefill_s:.3}"
        );
    }
    let projection = if depths == PREFILL_DEPTHS {
        json!({
            "65536": project_prefill(&timings, 65_536),
            "131072": project_prefill(&timings, 131_072),
        })
    } else {
        Value::Null
    };
    Ok(json!({
        "engine":"qwenstein", "mode":"synthetic-prefill", "capacity":PREFILL_CAPACITY, "max_window":8,
        "sample_tokens":PREFILL_SAMPLE, "chunk_tokens":if joined {
            PREFILL_SAMPLE as usize
        } else {
            LONG_CHUNK
        }, "sequences":PREFILL_SEQUENCES,
        "slots_per_pool":slots, "samples":samples, "projected_ttft_s":projection,
    }))
}

fn project_prefill(timings: &[f64], tokens: u32) -> f64 {
    (0..tokens)
        .step_by(PREFILL_SAMPLE as usize)
        .map(|position| {
            let right = PREFILL_DEPTHS.partition_point(|&depth| depth <= position);
            let left = right - 1;
            let offset = (position - PREFILL_DEPTHS[left]) as f64;
            let interval = (PREFILL_DEPTHS[right] - PREFILL_DEPTHS[left]) as f64;
            timings[left] + (timings[right] - timings[left]) * offset / interval
        })
        .sum()
}

fn long_prefill_bench(session: &mut Session<'_>, chunks: &[Vec<u32>]) -> io::Result<Value> {
    if !session.uses_prefill_jobs(LONG_CHUNK) {
        return Err(invalid("long prefill requires the E7a batched path"));
    }
    let mut first = 0;
    let mut chunk_s = Vec::with_capacity(chunks.len());
    let started = Instant::now();
    for (index, tokens) in chunks.iter().enumerate() {
        let step = Instant::now();
        first = session.prefill_chunk(tokens, false, |_, _| Ok(()))?;
        chunk_s.push(step.elapsed().as_secs_f64());
        let position = session.position();
        if position != (index + 1) * LONG_CHUNK {
            return Err(io::Error::other(
                "long prefill did not commit its full chunk",
            ));
        }
        eprintln!(
            "bench long prefill chunk {}/{} committed {position} tokens",
            index + 1,
            chunks.len()
        );
    }
    let prefill_s = started.elapsed().as_secs_f64();
    let prompt_tokens = session.position();
    let started = Instant::now();
    let mut decode_ids = Vec::with_capacity(LONG_DECODE);
    let mut next = first;
    let mut misses = 0u64;
    for _ in 0..LONG_DECODE {
        decode_ids.push(next);
        next = session.step_greedy(next)?;
        misses += u64::from(session.last_misses());
    }
    let decode_s = started.elapsed().as_secs_f64();
    if session.position() != LONG_CAPACITY as usize {
        return Err(io::Error::other(
            "long decode did not commit all 64 generated inputs",
        ));
    }
    Ok(json!({
        "engine": "qwenstein", "status": "complete", "mode": "long-prefill", "ctx": prompt_tokens,
        "k": 1, "repeats": 1, "capacity": LONG_CAPACITY, "prompt_tokens": prompt_tokens,
        "chunk_tokens": LONG_CHUNK, "chunks_s": chunk_s, "sequences": LONG_SEQUENCES,
        "prefill_s": prefill_s, "cold_ttft_s": prefill_s, "prefill_tps": prompt_tokens as f64 / prefill_s,
        "decode_steps": LONG_DECODE, "decode_s": decode_s, "decode_tps": LONG_DECODE as f64 / decode_s,
        "decode_input_ids": decode_ids, "hit_rate": 1.0 - misses as f64 / (LONG_DECODE * BLOCKS * 8) as f64,
        "committed_position": session.position(),
    }))
}

fn synthetic_depth_bench(
    session: &mut Session<'_>,
    fixture: &Fixture,
    depth: u32,
) -> io::Result<Value> {
    let start = Instant::now();
    prefill(session, &fixture.prompt_ids)?;
    let prefill_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    session.extend_synthetic_depth(depth)?;
    let tile_s = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut misses = 0u64;
    for &id in &fixture.cold_output_ids {
        session.step_greedy(id)?;
        misses += u64::from(session.last_misses());
    }
    let decode_s = start.elapsed().as_secs_f64();
    let steps = fixture.cold_output_ids.len();
    Ok(json!({
        "engine":"qwenstein", "mode":"synthetic-depth-teacher-forced", "ctx":depth, "k":1,
        "fixture_tokens":fixture.prompt_ids.len(), "decode_steps":steps, "decode_s":decode_s,
        "decode_tps":steps as f64 / decode_s, "fixture_prefill_s":prefill_s, "tile_s":tile_s,
        "hit_rate":1.0 - misses as f64 / (BLOCKS * 8 * steps) as f64,
    }))
}

fn prefill(session: &mut Session<'_>, ids: &[u32]) -> io::Result<u32> {
    let (&last, prefix) = ids
        .split_last()
        .ok_or_else(|| invalid("empty bench prefix"))?;
    for &id in prefix {
        session.ingest(id)?;
    }
    session.prefill_greedy(last)
}

struct Decoded {
    elapsed_s: f64,
    misses: u64,
    misses_by_layer: [u64; BLOCKS],
    cpu_nanos: u64,
    matches: usize,
    history: Vec<u32>,
}

fn decode(
    session: &mut Session<'_>,
    mut next: u32,
    expected: &[u32],
    teacher_forced: bool,
    measure_cpu: bool,
) -> io::Result<Decoded> {
    let start = Instant::now();
    let mut misses = 0;
    let mut misses_by_layer = [0; BLOCKS];
    let mut cpu_nanos = 0;
    let mut matches = 0;
    let mut history = Vec::with_capacity(expected.len());
    for (i, &want) in expected.iter().enumerate() {
        matches += usize::from(next == want);
        let id = if teacher_forced { want } else { next };
        history.push(id);
        if i + 1 < expected.len() {
            next = session.step_greedy(id)?;
            let count = session.last_misses();
            misses += u64::from(count);
            if measure_cpu {
                let (layers, nanos) = session.token_cpu_stats()?;
                if layers.iter().sum::<u32>() != count {
                    return Err(io::Error::other(
                        "CPU miss counters disagree with CUDA token receipt",
                    ));
                }
                for (total, layer) in misses_by_layer.iter_mut().zip(layers) {
                    *total += u64::from(layer);
                }
                cpu_nanos += nanos;
            }
        }
    }
    Ok(Decoded {
        elapsed_s: start.elapsed().as_secs_f64(),
        misses,
        misses_by_layer,
        cpu_nanos,
        matches,
        history,
    })
}

fn scenario(
    session: &mut Session<'_>,
    fixture: &Fixture,
    teacher_forced: bool,
    profiling: bool,
    window_suffix: bool,
) -> io::Result<Value> {
    session.reset()?;
    let start = Instant::now();
    prefill(session, &fixture.prompt_ids[..512])?;
    let warmup_s = start.elapsed().as_secs_f64();
    session.reset()?;
    let start = Instant::now();
    let first = if window_suffix {
        session.prefill_prompt(&fixture.prompt_ids, || Ok(()))?
    } else {
        session.with_prefill_routes(|session| {
            if session.uses_prefill_jobs(fixture.prompt_ids.len()) {
                session.prefill_chunk(&fixture.prompt_ids, false, |_, _| Ok(()))
            } else {
                prefill(session, &fixture.prompt_ids)
            }
        })?
    };
    let prefill_s = start.elapsed().as_secs_f64();
    let count = fixture.cold_output_ids.len() - 1;
    if profiling {
        session.profile_enable(true)?;
    }
    session.measure_cpu(true)?;
    let cold = decode(
        session,
        first,
        &fixture.cold_output_ids,
        teacher_forced,
        true,
    );
    session.measure_cpu(false)?;
    if profiling {
        session.profile_enable(false)?;
    }
    let cold = cold?;
    let phases = if profiling {
        session.profile_read(count)?
    } else {
        Map::new()
    };
    let cached = fixture.prompt_ids.len() + count;
    if session.position() != cached {
        return Err(io::Error::other(
            "cold decode stopped before the frozen frontier",
        ));
    }
    let mut suffix = Vec::with_capacity(1 + fixture.warm_suffix_ids.len());
    let boundary_s = if window_suffix {
        let start = Instant::now();
        session.ingest(cold.history[count])?;
        Some(start.elapsed().as_secs_f64())
    } else {
        suffix.push(cold.history[count]);
        None
    };
    suffix.extend_from_slice(&fixture.warm_suffix_ids);
    let cached = session.position();
    let start = Instant::now();
    session.save_checkpoint()?;
    let saved_s = start.elapsed().as_secs_f64();
    let control = if window_suffix {
        let start = Instant::now();
        session.restore_checkpoint()?;
        let next = prefill(session, &suffix)?;
        Some((next, start.elapsed().as_secs_f64()))
    } else {
        None
    };
    let start = Instant::now();
    session.restore_checkpoint()?;
    let first = if window_suffix {
        session.prefill_prompt(&suffix, || Ok(()))?
    } else {
        session.with_prefill_routes(|session| prefill(session, &suffix))?
    };
    let warm_ttft_s = start.elapsed().as_secs_f64();
    let warm = decode(
        session,
        first,
        &fixture.warm_output_ids,
        teacher_forced,
        false,
    )?;
    let decode_tps = count as f64 / cold.elapsed_s;
    let misses = cold.misses as f64 / count as f64;
    let hit_rate_by_layer = cold
        .misses_by_layer
        .map(|layer| 1.0 - layer as f64 / (8.0 * count as f64));
    let cpu_us = cold.cpu_nanos as f64 / 1000.0;
    Ok(json!({
        "warmup_s":warmup_s, "prefill_s":prefill_s,
        "cold_decode_s":cold.elapsed_s, "cold_committed_decode_tokens_s":decode_tps,
        "cold_checkpoint_save_s":saved_s, "warm_decode_s":warm.elapsed_s,
        "decode_tps":decode_tps, "prefill_tps":fixture.prompt_ids.len() as f64 / prefill_s,
        "cold_ttft_s":prefill_s, "warm_ttft_s":warm_ttft_s,
        "cold_boundary_ingest_s":boundary_s,
        "warm_control_first_id":control.map(|(id, _)| id),
        "warm_control_ttft_s":control.map(|(_, seconds)| seconds),
        "warm_first_id":first,
        "hit_rate":1.0 - misses / 320.0, "n_miss_per_tok":misses,
        "hit_rate_by_layer":hit_rate_by_layer.as_slice(),
        "cpu_us_per_token":cpu_us / count as f64,
        "cpu_us_per_miss": (cold.misses != 0).then(|| cpu_us / cold.misses as f64),
        "cold_matches":cold.matches, "warm_matches":warm.matches,
        "cold_history_ids":cold.history, "warm_history_ids":warm.history,
        "warm_cached_tokens":cached, "warm_ingested_ids":suffix,
        "phases_ms":phases,
    }))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
#[test]
fn window_suffix_requires_static_graphs() {
    let args = [
        "a.gguf",
        "b.gguf",
        "fixture.json",
        "--window-suffix",
        "--adapt",
        "1",
    ]
    .map(OsString::from);
    assert_eq!(
        run(&args).unwrap_err().to_string(),
        "--window-suffix requires a static graph run"
    );
}

#[cfg(test)]
#[test]
fn long_prefill_requires_a_single_corpus_run() {
    let mut args = ["a.gguf", "b.gguf", "fixture.json", "--long-prefill"]
        .map(OsString::from)
        .to_vec();
    let missing = run(&args).unwrap_err();
    assert_eq!(missing.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        missing.to_string(),
        "long prefill requires code and mixed4k corpus sequences"
    );

    args.extend(["--corpus", "corpus.json", "--repeats", "2"].map(OsString::from));
    let repeated = run(&args).unwrap_err();
    assert_eq!(repeated.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(
        repeated.to_string(),
        "long prefill requires one static run at capacity 16448"
    );
}

#[cfg(test)]
#[test]
fn synthetic_prefill_rejects_a_partial_projection_curve() {
    let args = [
        "a.gguf",
        "b.gguf",
        "fixture.json",
        "--synthetic-prefill-at",
        "0",
        "--synthetic-prefill-at",
        "32768",
        "--chunk",
        "8192",
        "--corpus",
        "corpus.json",
    ]
    .map(OsString::from);
    assert_eq!(
        run(&args).unwrap_err().to_string(),
        "synthetic prefill requires one depth or the ordered curve 0/32K/64K/128K"
    );
}

#[cfg(test)]
#[test]
fn synthetic_prefill_projection_sums_interpolated_chunk_starts() {
    let sample_seconds = [2.0, 4.0, 6.0, 10.0];
    assert_eq!(project_prefill(&sample_seconds, 65_536), 30.0);
    assert_eq!(project_prefill(&sample_seconds, 131_072), 92.0);
}

#[cfg(test)]
#[test]
fn soak_requires_a_corpus_before_session_creation() {
    let args = [
        "a.gguf",
        "b.gguf",
        "fixture.json",
        "--soak",
        "--soak-dir",
        "logs",
    ]
    .map(OsString::from);
    assert_eq!(
        run(&args).unwrap_err().to_string(),
        "--soak requires --corpus"
    );
}

#[cfg(test)]
#[test]
fn synthetic_depth_requires_explicit_routes_before_loading_weights() {
    let args = [
        "a.gguf",
        "b.gguf",
        "fixture.json",
        "--synthetic-depth",
        "16384",
        "--capacity",
        "20480",
    ]
    .map(OsString::from);
    assert_eq!(
        run(&args).unwrap_err().to_string(),
        "--synthetic-depth requires --heldout-routes FILE"
    );
}
