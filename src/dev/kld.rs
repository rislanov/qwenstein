use super::Session;
use crate::{embedding::VOCAB, gguf::Model};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    ffi::OsString,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};

#[path = "kld_score.rs"]
mod score;
use score::{Measure, Scorer, row_bytes};

const CAPACITY: usize = 4096;
const SHORT_SUFFIX: usize = 15;
const SUFFIX_SCORE_PREFIX_CHUNK: usize = 512;
const THRESHOLDS: &[u8] = include_bytes!("../../tests/quality/kld/thresholds.json");
const N0: &[u8] = include_bytes!("../../tests/quality/kld/n0.json");
const CONFIDENCE: [usize; 3] = [1, 2, 4];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SuffixScore {
    Tail,
    All,
}

pub fn run(args: &[OsString]) -> io::Result<()> {
    let [shard_a, shard_b, flags @ ..] = args else {
        return Err(invalid("kld requires two GGUF shards"));
    };
    let mut reference = None;
    let mut corpus = None;
    let mut set = None;
    let mut mode = None;
    let mut profile = None;
    let mut window_size = None;
    let mut window_suffix = None;
    let mut suffix_score = None;
    let mut adapt = None;
    let mut workers = None;
    let pairs = flags.chunks_exact(2);
    if !pairs.remainder().is_empty() {
        return Err(invalid("every kld option requires a value"));
    }
    for pair in pairs {
        let [flag, value] = pair else { unreachable!() };
        let dest = match flag.to_str() {
            Some("--ref") => &mut reference,
            Some("--corpus") => &mut corpus,
            Some("--set") => &mut set,
            Some("--mode") => &mut mode,
            Some("--profile-file") => &mut profile,
            Some("--window-size") => &mut window_size,
            Some("--window-suffix") => &mut window_suffix,
            Some("--suffix-score") => &mut suffix_score,
            Some("--adapt") => &mut adapt,
            Some("--cpu-workers") => &mut workers,
            _ => return Err(invalid("unknown kld option")),
        };
        if value.is_empty()
            || value.to_string_lossy().starts_with("--")
            || dest.replace(value.as_os_str()).is_some()
        {
            return Err(invalid("invalid or repeated kld option"));
        }
    }
    let (Some(reference), Some(corpus), Some(set), Some(mode)) = (reference, corpus, set, mode)
    else {
        return Err(invalid("kld requires --ref, --corpus, --set and --mode"));
    };
    if !matches!(set.to_str(), Some("quick" | "full")) {
        return Err(invalid("kld expects --set quick|full"));
    }
    let mode = mode
        .to_str()
        .filter(|&mode| matches!(mode, "decode" | "prefill" | "window"))
        .ok_or_else(|| invalid("kld expects --mode decode|prefill|window"))?;
    let window_size = match (mode, window_size) {
        ("window", Some(width)) => Some(
            width
                .to_str()
                .and_then(|width| width.parse::<usize>().ok())
                .filter(|width| (2..=super::engine::generation::MAX_WINDOW).contains(width))
                .ok_or_else(|| invalid("kld window size must be 2 through 8"))?,
        ),
        ("window", None) | (_, Some(_)) => {
            return Err(invalid("kld window mode requires --window-size"));
        }
        _ => None,
    };
    let window_suffix = match (mode, window_suffix) {
        ("prefill", Some(value)) if value == "1" => true,
        (_, Some(_)) => return Err(invalid("--window-suffix 1 requires --mode prefill")),
        _ => false,
    };
    let suffix_score = match (window_suffix, suffix_score) {
        (true, Some(value)) if value == "all" && set == "quick" => Some(SuffixScore::All),
        (_, Some(_)) => {
            return Err(invalid(
                "--suffix-score all requires --window-suffix 1 and --set quick",
            ));
        }
        (true, None) => Some(SuffixScore::Tail),
        _ => None,
    };
    let adapt = match adapt.and_then(|value| value.to_str()) {
        Some("0") => false,
        Some("1") if window_size.is_none() && suffix_score.is_none() => true,
        _ if adapt.is_none() => false,
        _ => {
            return Err(invalid(
                "kld --adapt expects 0 or 1 with plain decode or prefill",
            ));
        }
    };
    let limit = workers
        .map(|value| super::worker_limit(value.to_str().unwrap_or_default()))
        .transpose()?
        .flatten();
    super::configure_cpu_workers(limit)?;
    compare(
        shard_a.as_ref(),
        shard_b.as_ref(),
        reference.as_ref(),
        corpus.as_ref(),
        set == "quick",
        profile.map(Path::new),
        mode,
        window_size,
        suffix_score,
        adapt,
        false,
    )
}

struct Sequence {
    name: String,
    index: usize,
    ids: Vec<u32>,
}

/// Records supplemental teacher-forced routes without changing the frozen KLD corpus.
pub fn capture_routes(args: &[OsString]) -> io::Result<()> {
    let [shard_a, shard_b, input] = args else {
        return Err(invalid(
            "capture-routes requires two GGUF shards and a corpus JSON file",
        ));
    };
    if std::env::var_os("QWENSTEIN_ENGINE_ROUTE_LOG").is_none() {
        return Err(invalid(
            "capture-routes requires QWENSTEIN_ENGINE_ROUTE_LOG",
        ));
    }
    let raw = fs::read(Path::new(input))?;
    let (from, sequences) = corpus(&raw, false)?;
    super::configure_cpu_workers(None)?;
    let model = Arc::new(Model::open(shard_a, shard_b)?);
    // The model holds both pinned file guards for the weight mappings.
    let weights = unsafe { model.map_weights()? };
    let mut executor = Session::load_decode(
        Arc::clone(&model),
        &weights,
        CAPACITY as u32,
        Session::eager_requested(),
    )?;
    for sequence in sequences {
        executor.reset()?;
        executor.with_active_workers(|executor| {
            for &id in &sequence.ids[..from] {
                executor.ingest(id)?;
            }
            for &id in &sequence.ids[from..] {
                executor.step_greedy(id)?;
            }
            Ok(())
        })?;
        eprintln!(
            "routes {}/{}: {} tokens",
            sequence.name,
            sequence.index,
            sequence.ids.len()
        );
    }
    Ok(())
}

fn corpus(raw: &[u8], quick: bool) -> io::Result<(usize, Vec<Sequence>)> {
    let input: Value = serde_json::from_slice(raw)?;
    let from = input["score_from"]
        .as_u64()
        .filter(|&n| n < CAPACITY as u64)
        .ok_or_else(|| invalid("invalid KLD score_from"))? as usize;
    let selection: HashSet<_> = if quick {
        let list: Vec<String> = serde_json::from_value(input["quick"].clone())?;
        list.into_iter().collect()
    } else {
        HashSet::new()
    };
    let sets = input["sets"]
        .as_object()
        .ok_or_else(|| invalid("missing KLD corpus sets"))?;
    let mut sequences = Vec::new();
    for (name, items) in sets {
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return Err(invalid("invalid KLD corpus set name"));
        }
        let items = items
            .as_array()
            .ok_or_else(|| invalid("invalid KLD corpus set"))?;
        for (index, tokens) in items.iter().enumerate() {
            if quick && !selection.contains(&format!("{name}/{index}")) {
                continue;
            }
            let ids: Vec<u32> = serde_json::from_value(tokens.clone())?;
            if ids.len() <= from
                || ids.len() > CAPACITY
                || ids.iter().any(|&id| id as usize >= VOCAB)
            {
                return Err(invalid("invalid KLD corpus sequence"));
            }
            sequences.push(Sequence {
                name: name.clone(),
                index,
                ids,
            });
        }
    }
    if sequences.is_empty() || (quick && sequences.len() != selection.len()) {
        return Err(invalid("incomplete quick selection"));
    }
    Ok((from, sequences))
}

fn compare(
    shard_a: &Path,
    shard_b: &Path,
    reference: &Path,
    corpus_path: &Path,
    quick: bool,
    profile: Option<&Path>,
    mode: &str,
    window_size: Option<usize>,
    suffix_score: Option<SuffixScore>,
    adapt: bool,
    server_quick: bool,
) -> io::Result<()> {
    let start = Instant::now();
    let threshold: Value = serde_json::from_slice(THRESHOLDS)?;
    let tier_b = TierB22::read(&threshold)?;
    let raw = fs::read(corpus_path)?;
    for (key, value) in [("corpus_sha256", &raw[..]), ("n0_sha256", N0)] {
        if threshold[key].as_str() != Some(format!("{:x}", Sha256::digest(value)).as_str()) {
            return Err(invalid("KLD input hash disagrees with thresholds"));
        }
    }
    let (from, sequences) = corpus(&raw, quick)?;
    let mut scorer = Scorer::new()?;
    let model = Arc::new(Model::open(shard_a, shard_b)?);
    // Both maps and the worker pool retain the exact validated GGUF files.
    let weights = unsafe { model.map_weights()? };
    let eager = Session::eager_requested();
    let mut executor = if server_quick {
        Session::load_server(
            Arc::clone(&model),
            &weights,
            CAPACITY as u32,
            eager,
            profile,
            false,
        )?
    } else if window_size.is_some() || suffix_score.is_some() {
        Session::load_window_profile(
            Arc::clone(&model),
            &weights,
            CAPACITY as u32,
            eager,
            profile,
            false,
        )?
    } else {
        Session::load_profile(
            Arc::clone(&model),
            &weights,
            CAPACITY as u32,
            eager,
            profile,
            adapt,
        )?
    };
    let mut window_logits = vec![0.0; window_size.unwrap_or(0) * VOCAB];
    let mut next = vec![0; window_size.unwrap_or(0)];
    let mut rows = Vec::new();
    let mut positions = BufWriter::new(File::create("positions.jsonl")?);
    let mut bytes = [0u8; row_bytes()];
    let mut decode_tps = Vec::new();
    for sequence in &sequences {
        let path = reference
            .join(&sequence.name)
            .join(format!("{}.bin", sequence.index));
        let file = File::open(&path)?;
        let count = sequence.ids.len() - from;
        if file.metadata()?.len() != (12 + count * bytes.len()) as u64 {
            return Err(invalid("KLD reference file length mismatch"));
        }
        let mut reader = BufReader::new(file);
        let mut header = [0u8; 12];
        reader.read_exact(&mut header)?;
        if &header[..4] != b"QKL2"
            || read_u32(&header[4..8]) != count as u32
            || read_u32(&header[8..]) != 256
        {
            return Err(invalid("KLD reference shape or format mismatch"));
        }
        executor.reset()?;
        let mut record = |position: usize, logits: &[f32]| -> io::Result<()> {
            reader.read_exact(&mut bytes)?;
            let result = scorer.compare(&bytes, logits)?;
            let observed = Observation {
                sequence,
                position,
                result,
            };
            serde_json::to_writer(&mut positions, &observed.json())?;
            writeln!(positions)?;
            rows.push(observed);
            if (position + 1).is_multiple_of(512) || position + 1 == sequence.ids.len() {
                eprintln!(
                    "kld {}/{} {}/{} positions in {:.2}s",
                    sequence.name,
                    sequence.index,
                    position + 1,
                    sequence.ids.len(),
                    start.elapsed().as_secs_f64()
                );
                positions.flush()?;
            }
            Ok(())
        };
        if let Some(width) = window_size {
            executor.with_active_workers(|executor| {
                for (index, tokens) in sequence.ids.chunks(width).enumerate() {
                    let first = index * width;
                    if tokens.len() == 1 {
                        let row = executor.step_logits(tokens[0])?;
                        if first >= from {
                            record(first, row)?;
                        }
                    } else {
                        let logits = &mut window_logits[..tokens.len() * VOCAB];
                        executor.verify_window(tokens, &mut next[..tokens.len()], Some(logits))?;
                        for (offset, row) in logits
                            .chunks_exact(VOCAB)
                            .enumerate()
                            .skip(from.saturating_sub(first))
                        {
                            record(first + offset, row)?;
                        }
                    }
                }
                Ok(())
            })?;
        } else if suffix_score == Some(SuffixScore::All) {
            executor.with_active_workers(|executor| {
                for &id in &sequence.ids[..from] {
                    executor.ingest(id)?;
                }
                for ids in sequence.ids[from..].chunks(SHORT_SUFFIX) {
                    score_suffix(executor, ids, &mut record)?;
                }
                Ok(())
            })?;
        } else if mode == "prefill" {
            let suffix = if suffix_score == Some(SuffixScore::Tail) {
                SHORT_SUFFIX.min(count)
            } else {
                0
            };
            let split = sequence.ids.len() - suffix;
            let prefix_chunk = if suffix != 0 {
                SUFFIX_SCORE_PREFIX_CHUNK
            } else {
                split
            };
            executor.with_prefill_routes(|executor| {
                for (chunk, prefix) in sequence.ids[..split].chunks(prefix_chunk).enumerate() {
                    executor.prefill_chunk(prefix, true, |first, logits| {
                        let first = chunk * prefix_chunk + first;
                        let skip = from.saturating_sub(first);
                        for (index, row) in logits.chunks_exact(VOCAB).enumerate().skip(skip) {
                            record(first + index, row)?;
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })?;
            if suffix != 0 {
                executor.with_active_workers(|executor| {
                    score_suffix(executor, &sequence.ids[split..], &mut record)
                })?;
            }
        } else {
            for &id in &sequence.ids[..from] {
                executor.ingest(id)?;
            }
            let mut elapsed = std::time::Duration::ZERO;
            for (index, &id) in sequence.ids[from..].iter().enumerate() {
                if server_quick {
                    let clock = Instant::now();
                    let logits = executor.step_logits(id)?;
                    elapsed += clock.elapsed();
                    record(from + index, logits)?;
                } else {
                    record(from + index, executor.step_logits(id)?)?;
                }
            }
            if server_quick {
                decode_tps.push(count as f64 / elapsed.as_secs_f64());
            }
        }
    }
    let mut report = report(&rows, &threshold, &tier_b, quick)?;
    report["engine"] = json!("qwenstein");
    report["mode"] = json!(mode);
    if adapt {
        report["adapt"] = json!(true);
    }
    if let Some(width) = window_size {
        report["window_size"] = json!(width);
    }
    if let Some(score) = suffix_score {
        report["short_suffix"] = match score {
            SuffixScore::All => {
                json!({"tokens": SHORT_SUFFIX, "scoring": "all", "unscored_prefix": from})
            }
            SuffixScore::Tail => json!({"tokens": SHORT_SUFFIX, "scoring": "tail",
                                        "cold_prefix_chunk": SUFFIX_SCORE_PREFIX_CHUNK}),
        };
    }
    report["selection"] = json!(if quick { "quick" } else { "full" });
    report["elapsed_s"] = json!(start.elapsed().as_secs_f64());
    if server_quick {
        let budget = executor.budget()?;
        report["decode_tps"] = json!(decode_tps);
        report["slots_per_pool"] = json!(budget.slots_per_pool);
        report["arena_bytes"] = json!(budget.arena_bytes);
        report["expert_budget_bytes"] = json!(budget.expert_budget_bytes);
    }
    let verdict = report["status"].as_str().unwrap();
    let output = File::create("report.json")?;
    let mut output = BufWriter::new(output);
    serde_json::to_writer_pretty(&mut output, &report)?;
    writeln!(output)?;
    output.flush()?;
    println!(
        "Tier B {verdict} ({}, {} positions) — report.json",
        report["selection"].as_str().unwrap(),
        rows.len()
    );
    if verdict == "PASS" {
        Ok(())
    } else {
        Err(io::Error::other("Tier B limits exceeded"))
    }
}

fn score_suffix(
    executor: &mut Session<'_>,
    ids: &[u32],
    record: &mut impl FnMut(usize, &[f32]) -> io::Result<()>,
) -> io::Result<()> {
    let first = executor.position();
    executor.save_checkpoint()?;
    for end in 1..=ids.len() {
        executor.restore_checkpoint()?;
        let (_, logits) = executor.prefill_short_suffix(&ids[..end], true)?;
        record(first + end - 1, logits)?;
    }
    Ok(())
}

fn read_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().unwrap())
}

struct Observation<'a> {
    sequence: &'a Sequence,
    position: usize,
    result: Measure,
}

impl Observation<'_> {
    fn json(&self) -> Value {
        json!({"set": self.sequence.name, "sequence": self.sequence.index, "pos": self.position,
            "kld": self.result.kld, "top1": u8::from(self.result.top1), "top5": f64::from(self.result.top5) / 5.0,
            "margin": self.result.margin})
    }
}

#[derive(Default)]
struct Metrics {
    kld: Vec<f64>,
    top1: usize,
    top5: usize,
    confident: [(usize, usize); CONFIDENCE.len()],
}

impl Metrics {
    fn push(&mut self, value: Measure) {
        self.kld.push(value.kld);
        self.top1 += usize::from(value.top1);
        self.top5 += usize::from(value.top5);
        for (tau, (count, correct)) in CONFIDENCE.into_iter().zip(&mut self.confident) {
            if value.margin >= tau as f64 {
                *count += 1;
                *correct += usize::from(value.top1);
            }
        }
    }

    fn json(&mut self) -> Value {
        self.kld.sort_unstable_by(f64::total_cmp);
        let n = self.kld.len();
        let span = n as f64;
        let mean = self.kld.iter().sum::<f64>() / span;
        let quantile = |p: f64| self.kld[(p * span).ceil() as usize - 1];
        let conf = CONFIDENCE
            .into_iter()
            .zip(self.confident)
            .map(|(tau, (count, correct))| {
                let top1 = (count != 0).then(|| correct as f64 / count as f64);
                (tau.to_string(), json!({"count": count, "top1": top1}))
            })
            .collect::<serde_json::Map<_, _>>();
        json!({"count":n, "mean":mean, "median":0.5 * (self.kld[(n-1)/2] + self.kld[n/2]),
            "p99":quantile(0.99), "p999":quantile(0.999), "top1":self.top1 as f64 / span,
            "top5":self.top5 as f64 / (5.0 * span), "conf":conf})
    }
}

fn report(
    rows: &[Observation<'_>],
    thresholds: &Value,
    tier_b: &TierB22,
    quick: bool,
) -> io::Result<Value> {
    let mut overall = Metrics::default();
    let mut sets: BTreeMap<&str, Metrics> = BTreeMap::new();
    let mut buckets: BTreeMap<&str, Metrics> = BTreeMap::new();
    for observed in rows {
        let value = observed.result;
        overall.push(value);
        sets.entry(&observed.sequence.name).or_default().push(value);
        let bucket = match observed.position {
            0..=1023 => "0-1K",
            1024..=2047 => "1-2K",
            _ => "2-4K",
        };
        buckets.entry(bucket).or_default().push(value);
    }
    let mut result = overall.json();
    let stats = |metrics: BTreeMap<&str, Metrics>| {
        metrics
            .into_iter()
            .map(|(name, mut stats)| (name.to_owned(), stats.json()))
            .collect::<serde_json::Map<_, _>>()
    };
    result["sets"] = Value::Object(stats(sets));
    result["buckets"] = Value::Object(stats(buckets));
    let numbers = |value: &Value| {
        value
            .as_f64()
            .ok_or_else(|| invalid("missing Tier B metric"))
    };
    let mut failed = Vec::new();
    for (metric, limit) in [
        ("mean", "mean_max"),
        ("p99", "p99_max"),
        ("p999", "p999_max"),
    ] {
        if numbers(&result[metric])? > numbers(&thresholds[limit])? {
            failed.push(metric.to_owned());
        }
    }
    if numbers(&result["top1"])? < numbers(&thresholds["top1_min"])? {
        failed.push("top1".to_owned());
    }
    for (name, metrics) in result["sets"].as_object().unwrap() {
        if numbers(&metrics["mean"])? > numbers(&thresholds["sets_mean_max"][name])? {
            failed.push(format!("sets.{name}.mean"));
        }
    }
    if numbers(&result["buckets"]["2-4K"]["mean"])?
        > numbers(&result["buckets"]["0-1K"]["mean"])?
            * numbers(&thresholds["late_to_early_mean_max"])?
    {
        failed.push("buckets.2-4K.mean".to_owned());
    }
    tier_b.check(&mut result, &mut failed, quick)?;
    result["tier_b_version"] = json!("2.2");
    let mut worst: Vec<_> = rows.iter().collect();
    worst.sort_unstable_by(|a, b| {
        b.result.kld.total_cmp(&a.result.kld).then_with(|| {
            (&a.sequence.name, a.sequence.index, a.position).cmp(&(
                &b.sequence.name,
                b.sequence.index,
                b.position,
            ))
        })
    });
    result["worst"] = json!(
        worst
            .iter()
            .take(50)
            .map(|row| row.json())
            .collect::<Vec<_>>()
    );
    result["status"] = json!(if failed.is_empty() { "PASS" } else { "FAIL" });
    result["failed"] = json!(failed);
    Ok(result)
}

struct TierB22 {
    tau: String,
    conf_top1_min: f64,
    mean_max: f64,
    p99_max: f64,
    top1_min: f64,
}

impl TierB22 {
    fn read(thresholds: &Value) -> io::Result<Self> {
        let tau = thresholds["conf_tau"]
            .as_u64()
            .filter(|&tau| matches!(tau, 1 | 2))
            .ok_or_else(|| invalid("invalid Tier B confidence threshold"))?;
        let conf_top1_min = thresholds["conf_top1_min"]
            .as_f64()
            .filter(|v| (0.0..=1.0).contains(v))
            .ok_or_else(|| invalid("invalid Tier B confidence agreement limit"))?;
        let baseline = |name| {
            thresholds["baseline"][name]
                .as_f64()
                .filter(|&v| v >= 0.0 && (name != "top1" || v <= 1.0))
                .ok_or_else(|| invalid("invalid Tier B regression baseline"))
        };
        Ok(Self {
            tau: tau.to_string(),
            conf_top1_min,
            mean_max: 1.25 * baseline("mean")?,
            p99_max: 1.25 * baseline("p99")?,
            top1_min: baseline("top1")? - 0.003,
        })
    }

    fn check(&self, report: &mut Value, failed: &mut Vec<String>, quick: bool) -> io::Result<()> {
        if report["conf"][&self.tau]["top1"]
            .as_f64()
            .is_none_or(|value| value < self.conf_top1_min)
        {
            failed.push(format!("conf.{}.top1", self.tau));
        }
        let metric = |name| {
            report[name]
                .as_f64()
                .ok_or_else(|| invalid("missing Tier B metric"))
        };
        let regression = [
            ("baseline.mean", metric("mean")? > self.mean_max),
            ("baseline.p99", metric("p99")? > self.p99_max),
            ("baseline.top1", metric("top1")? < self.top1_min),
        ]
        .into_iter()
        .filter_map(|(name, failed)| failed.then_some(name));
        if quick {
            report["regression_advisory"] = json!(regression.collect::<Vec<_>>());
        } else {
            failed.extend(regression.map(str::to_owned));
        }
        Ok(())
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned GGUF, Quick reference and exclusive Ada GPU"]
fn server_quick_4k() -> io::Result<()> {
    let path = |name| {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .expect(name)
    };
    compare(
        &path("QWEN_SHARD1"),
        &path("QWEN_SHARD2"),
        &path("QWEN_QUICK_REF"),
        &path("QWEN_QUICK"),
        true,
        Some(&path("QWEN_QUICK_PROFILE")),
        "decode",
        None,
        None,
        false,
        true,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_regression_and_confidence_are_required() {
        let thresholds = json!({"conf_tau": 2, "conf_top1_min": 0.98,
            "baseline": {"mean": 0.04, "p99": 0.8, "top1": 0.98}});
        let mut stats = json!({"mean": 0.05, "p99": 1.0, "top1": 0.977,
            "conf": {"2": {"count": 100, "top1": 0.98}}});
        let gate = TierB22::read(&thresholds).unwrap();
        let mut failures = Vec::new();
        gate.check(&mut stats, &mut failures, false).unwrap();
        assert!(failures.is_empty());

        stats["conf"]["2"] = json!({"count": 0, "top1": null});
        stats["mean"] = json!(0.051);
        stats["p99"] = json!(1.01);
        stats["top1"] = json!(0.976);
        gate.check(&mut stats, &mut failures, false).unwrap();
        assert_eq!(
            failures,
            [
                "conf.2.top1",
                "baseline.mean",
                "baseline.p99",
                "baseline.top1"
            ]
        );
        assert!(TierB22::read(&json!({"conf_tau": 2})).is_err());
        assert!(TierB22::read(&json!({})).is_err());
    }

    #[test]
    fn quick_regression_is_advisory() {
        let thresholds = json!({"conf_tau": 2, "conf_top1_min": 0.98,
            "baseline": {"mean": 0.04, "p99": 0.8, "top1": 0.98}});
        let mut stats = json!({"mean": 0.051, "p99": 1.01, "top1": 0.976,
            "conf": {"2": {"count": 100, "top1": 0.99}}});
        let gate = TierB22::read(&thresholds).unwrap();
        let mut failures = Vec::new();
        gate.check(&mut stats, &mut failures, true).unwrap();
        assert!(failures.is_empty(), "{failures:?}");
        assert_eq!(
            stats["regression_advisory"],
            json!(["baseline.mean", "baseline.p99", "baseline.top1"])
        );

        stats["conf"]["2"]["top1"] = json!(0.97);
        gate.check(&mut stats, &mut failures, true).unwrap();
        assert_eq!(failures, ["conf.2.top1"]);
    }
}
