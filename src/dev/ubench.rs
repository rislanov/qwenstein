use super::{
    arena::ExpertArena,
    plan::{BLOCKS, Plan, expert_planes},
};
use crate::{
    gguf::{MappedWeights, Model},
    quant::RowKernel,
};
use serde_json::json;
use std::{
    ffi::{OsString, c_void},
    hint::black_box,
    io,
    process::Command,
    time::{Duration, Instant},
};

#[repr(C)]
#[derive(Default)]
struct Samples {
    median_us: f64,
    p99_us: f64,
    max_us: f64,
}

unsafe extern "C" {
    fn qw_ubench_qsa_depth(groups: i32, micros: *mut f32) -> i32;
    fn qw_ubench_arena_dram(host: *const c_void, bytes: usize, samples: *mut f64) -> i32;
    fn qw_ubench_arena_h2d(host: *const c_void, bytes: usize, samples: *mut f64) -> i32;
    fn qw_ubench_sync(op: i32, out: *mut Samples) -> i32;
    fn qw_ubench_doorbell(op: i32, out: *mut Samples) -> i32;
    fn qw_ubench_dram(e_cores: i32, page_mode: i32, gb_s: *mut f64, error: *mut u32) -> i32;
    fn qw_ubench_pin_p(core: i32) -> i32;
    fn qw_ubench_mmvq(
        kind: i32,
        weights: *const c_void,
        bytes: usize,
        row: i64,
        k: i32,
        m: i32,
        cols: i32,
        width: i32,
        out: *mut Samples,
    ) -> i32;
}

const SECTIONS: [&str; 6] = ["pcie", "sync", "doorbell", "ddr", "mmvq", "cpu_rows"];
const EXPERTS: [(&str, usize); 4] = [
    ("blk.0.ffn_gate_exps.weight", 1),
    ("blk.20.ffn_gate_exps.weight", 7),
    ("blk.32.ffn_gate_exps.weight", 1),
    ("blk.35.ffn_down_exps.weight", 3),
];

pub fn run(args: &[OsString]) -> io::Result<()> {
    if let [section, option, groups] = args
        && section == "qsa"
        && option == "--groups"
    {
        let groups = groups
            .to_str()
            .and_then(|value| value.parse::<i32>().ok())
            .filter(|value| matches!(value, 2048 | 8192 | 32768 | 65536))
            .ok_or_else(|| invalid("qsa --groups expects 2048, 8192, 32768 or 65536"))?;
        let mut times = [0.0; 4];
        let status = unsafe { qw_ubench_qsa_depth(groups, times.as_mut_ptr()) };
        if status != 0 || times.iter().any(|&time| !time.is_finite() || time <= 0.0) {
            return Err(io::Error::other(format!(
                "QSA depth timing failed: backend status {status}"
            )));
        }
        let [score, select, attention, total] = times;
        println!(
            "{}",
            json!({
                "section": "qsa", "source": "synthetic-f16-pools-q8_0-kv", "groups": groups,
                "context": groups * 4, "selected_rows": 2048,
                "score_us": score, "select_us": select, "attention_us": attention,
                "select_attention_us": select + attention, "combined_us": total,
            })
        );
        return Ok(());
    }
    if let [section, option, shard_a, shard_b] = args
        && section == "ddr"
        && option == "--arena"
    {
        let model = Model::open(shard_a, shard_b)?;
        // The model's read-only handles guard the mapped ranges.
        let weights = unsafe { model.map_weights()? };
        return arena_memory(&weights);
    }
    if matches!(args, [section, flag] if section == "doorbell" && flag == "--wait32-child") {
        sample("doorbell", "stream_wait_value", 2, qw_ubench_doorbell);
        return Ok(());
    }
    let [requested] = args else {
        return Err(invalid("ubench expects one section or all"));
    };
    let requested = requested
        .to_str()
        .ok_or_else(|| invalid("invalid section name"))?;
    if requested != "all" && !SECTIONS.contains(&requested) {
        return Err(invalid("unknown ubench section"));
    }
    let mut failed = false;
    for section in SECTIONS
        .into_iter()
        .filter(|s| requested == "all" || *s == requested)
    {
        let clock = Instant::now();
        let result = match section {
            "pcie" => {
                println!("{}", unmeasured("pcie", "transfer"));
                continue;
            }
            "sync" => timing(
                "sync",
                [
                    "empty_stream_sync",
                    "event_spin",
                    "event_blocking",
                    "graph_1",
                    "graph_50",
                    "graph_500",
                    "host_callback",
                ],
                qw_ubench_sync,
            ),
            "doorbell" => doorbell(),
            "ddr" => dram(),
            "mmvq" | "cpu_rows" => {
                let model = open_model()?;
                // The benchmark requires the original files to remain immutable during the run.
                let weights = unsafe { model.map_weights()? };
                if section == "mmvq" {
                    mmvq(&weights)
                } else {
                    cpu_rows(&weights)
                }
            }
            _ => unreachable!(),
        };
        let elapsed = clock.elapsed().as_secs_f64();
        if let Err(error) = result {
            println!(
                "{}",
                json!({"section":section,"status":"failed","error":error.to_string(),"elapsed_s":elapsed})
            );
            failed = true;
        } else if elapsed > 30.0 {
            println!(
                "{}",
                json!({"section":section,"status":"timeout","elapsed_s":elapsed})
            );
            failed = true;
        } else {
            println!(
                "{}",
                json!({"section":section,"status":"complete","elapsed_s":elapsed})
            );
        }
    }
    if failed {
        Err(io::Error::other("one or more ubench sections failed"))
    } else {
        Ok(())
    }
}

fn arena_memory(weights: &MappedWeights<'_>) -> io::Result<()> {
    let plan = Plan::read(weights)?;
    let mut arena = ExpertArena::read(weights, &plan)?;
    arena.register()?;
    let bytes = arena.all_bytes();
    let mut report = arena.timings();
    for (name, probe) in [
        (
            "ddr",
            qw_ubench_arena_dram as unsafe extern "C" fn(_, _, _) -> _,
        ),
        ("h2d", qw_ubench_arena_h2d),
    ] {
        let mut samples = [0.0; 3];
        let status = unsafe { probe(bytes.as_ptr().cast(), bytes.len(), samples.as_mut_ptr()) };
        if status != 0 {
            return Err(io::Error::other(format!(
                "host expert arena {name}: backend status {status}"
            )));
        }
        let mut sorted = samples;
        sorted.sort_by(f64::total_cmp);
        report[name] = json!({"gb_s": sorted[1], "samples_gb_s": samples});
    }
    for layer in 0..BLOCKS {
        for expert in [0, 1, 127, 255] {
            let original = expert_planes(plan.experts[layer], expert);
            if original != arena.planes(layer, expert) {
                return Err(io::Error::other(format!(
                    "expert arena byte mismatch at {layer}/{expert}"
                )));
            }
        }
    }
    report["byte_verified_experts"] = json!(BLOCKS * 4);
    println!("{report}");
    Ok(())
}

fn timing<const N: usize>(
    section: &str,
    operations: [&str; N],
    probe: unsafe extern "C" fn(i32, *mut Samples) -> i32,
) -> io::Result<()> {
    let mut failed = false;
    for (index, name) in operations.into_iter().enumerate() {
        let status = sample(section, name, index as i32, probe);
        failed |= status != 0;
    }
    if failed {
        Err(io::Error::other("required CUDA timing failed"))
    } else {
        Ok(())
    }
}

fn sample(
    section: &str,
    name: &str,
    index: i32,
    probe: unsafe extern "C" fn(i32, *mut Samples) -> i32,
) -> i32 {
    let mut samples = Samples::default();
    let status = unsafe { probe(index, &mut samples) };
    let result = if status == 0 {
        json!({"section":section,"operation":name,"median_us":samples.median_us,
            "p99_us":samples.p99_us,"max_us":samples.max_us,"samples":if section == "sync" {96} else {10000}})
    } else {
        json!({"section":section,"operation":name,"status":status})
    };
    println!("{result}");
    status
}

fn doorbell() -> io::Result<()> {
    let required = timing(
        "doorbell",
        ["mapped_spin", "host_callback"],
        qw_ubench_doorbell,
    );
    // The WDDM mem-op probe previously stalled with an outstanding device wait.
    // Give that variant a separate process with a bounded lifetime.
    let mut child = Command::new(std::env::current_exe()?)
        .args(["ubench", "doorbell", "--wait32-child"])
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if !status.success() {
                println!(
                    "{}",
                    json!({"section":"doorbell","operation":"stream_wait_value","exit":status.code()})
                );
            }
            break;
        }
        if start.elapsed() >= Duration::from_secs(5) {
            child.kill()?;
            child.wait()?;
            println!(
                "{}",
                json!({"section":"doorbell","operation":"stream_wait_value","status":"timeout"})
            );
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    required?;
    let mut readings = super::engine::measure_doorbell()?;
    readings.sort_unstable();
    println!(
        "{}",
        json!({"section":"doorbell", "operation":"executor_mapped_spin", "scope":"gpu_roundtrip",
            "median_us":(readings[4999] + readings[5000]) as f64 / 2000.0,
            "p99_us":readings[9899] as f64 / 1000.0, "max_us":readings[9999] as f64 / 1000.0,
            "samples":readings.len()})
    );
    Ok(())
}

fn unmeasured(section: &str, metric: &str) -> serde_json::Value {
    json!({"section": section, "metric": metric, "status": "not_measured"})
}

#[cfg(test)]
#[test]
fn unavailable_bandwidth_has_no_samples() {
    for (section, metric) in [("pcie", "transfer"), ("ddr", "p_only")] {
        let row = unmeasured(section, metric);
        assert_eq!(row["status"], "not_measured");
        assert!(
            row.as_object()
                .unwrap()
                .values()
                .all(serde_json::Value::is_string)
        );
    }
}

fn dram() -> io::Result<()> {
    println!("{}", unmeasured("ddr", "p_only"));
    let page_bytes = 4096;
    for e in [2, 4, 8] {
        let mut samples = [0.0f64; 3];
        let mut error = 0;
        let status = unsafe { qw_ubench_dram(e, 0, samples.as_mut_ptr(), &mut error) };
        if status != 0 {
            println!(
                "{}",
                json!({"section":"ddr","p":6,"e":e,"page_bytes":page_bytes,"status":status,"os_error":error})
            );
            check(status, "DRAM scan")?;
        }
        let mut ordered = samples;
        ordered.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"section":"ddr","p":6,"e":e,"page_bytes":page_bytes,"gb_s":ordered[1],"samples_gb_s":samples})
        );
    }
    Ok(())
}

fn mmvq(weights: &MappedWeights<'_>) -> io::Result<()> {
    for (name, plane) in [("blk.0.attn_qkv_gate.weight", 0), ("output.weight", 0)]
        .into_iter()
        .chain(EXPERTS)
    {
        let (tensor, bytes) = weights
            .get(name)
            .ok_or_else(|| invalid("missing pinned matvec weight"))?;
        let [k, m, ..] = tensor.dimensions.as_slice() else {
            return Err(invalid("invalid pinned matvec shape"));
        };
        let (k, m) = (*k as i32, *m as i32);
        let row = RowKernel::new(tensor.kind, k as usize)?.row_bytes();
        let plane_bytes = m as usize * row;
        let bytes = &bytes[plane * plane_bytes..(plane + 1) * plane_bytes];
        for cols in [1, 2, 4, 8] {
            for width in [1, 8] {
                let mut samples = Samples::default();
                let code = unsafe {
                    qw_ubench_mmvq(
                        tensor.kind as i32,
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        row as i64,
                        k,
                        m,
                        cols,
                        width,
                        &mut samples,
                    )
                };
                check(code, name)?;
                let reads = if width == 1 { cols } else { 1 };
                let gb_s = bytes.len() as f64 * f64::from(reads) / (samples.median_us * 1000.0);
                println!(
                    "{}",
                    json!({"section":"mmvq","matrix": name,"plane":plane,"kind": format!("{:?}",tensor.kind),
                    "columns":cols,"instantiation":width,"median_us":samples.median_us,"gb_s":gb_s})
                );
            }
        }
    }
    Ok(())
}

fn cpu_rows(weights: &MappedWeights<'_>) -> io::Result<()> {
    for (name, _) in EXPERTS {
        let (tensor, bytes) = weights
            .get(name)
            .ok_or_else(|| invalid("missing pinned CPU weight"))?;
        let k = tensor.dimensions[0] as usize;
        let kernel = RowKernel::new(tensor.kind, k)?;
        let width = kernel.row_bytes();
        let rows = bytes.len() / width;
        let input: Vec<_> = (0..k)
            .map(|index| (index % 73) as f32 * 0.01 - 0.32)
            .collect();
        let mut scratch = vec![0; kernel.activation_words()];
        let activation = kernel.encode(&input, &mut scratch)?;
        let mut timings = [0.0f64; 3];
        for elapsed in &mut timings {
            let start = Instant::now();
            std::thread::scope(|scope| {
                let mut workers = Vec::with_capacity(6);
                let (kernel, activation) = (&kernel, &activation);
                for core in 0..6 {
                    let data = &bytes[rows * core / 6 * width..rows * (core + 1) / 6 * width];
                    workers.push(scope.spawn(move || -> io::Result<()> {
                        check(unsafe { qw_ubench_pin_p(core as i32) }, "pin CPU rows")?;
                        for row in data.chunks_exact(width) {
                            black_box(kernel.dot(row, activation)?);
                        }
                        Ok(())
                    }));
                }
                for worker in workers {
                    worker
                        .join()
                        .map_err(|_| io::Error::other("row worker panicked"))??;
                }
                Ok::<(), io::Error>(())
            })?;
            *elapsed = start.elapsed().as_secs_f64();
        }
        timings.sort_by(f64::total_cmp);
        println!(
            "{}",
            json!({"section":"cpu_rows","matrix":name,"kind":format!("{:?}",tensor.kind),
            "threads":6,"ns_per_row":timings[1] * 1e9 / rows as f64,"gb_s":bytes.len() as f64 / (timings[1] * 1e9)})
        );
    }
    Ok(())
}

fn open_model() -> io::Result<Model> {
    let shard = |name| {
        std::env::var_os(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("set {name}")))
    };
    Model::open(shard("QWEN_SHARD1")?, shard("QWEN_SHARD2")?)
}

fn check(code: i32, action: &str) -> io::Result<()> {
    if code != 0 {
        return Err(io::Error::other(format!("{action}: backend status {code}")));
    }
    Ok(())
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
