use super::test_ops::{diff, env_path, floats};
use super::*;
use crate::gguf::Model;
use crate::quant::RowKernel;
use crate::runtime::cpu_pool::{CpuPool, MappedJob, PrefillWork, QvJob};
use crate::runtime::trace::{Kind, Trace};
use std::{sync::Arc, time::Instant};

const TIMEOUT: i32 = 4;
const CPU_FAILURE: i32 = 8;
const MOE_MISS: i32 = 14;
const WIDTH: usize = 2048;

#[test]
#[ignore = "requires exclusive target GPU"]
fn prefill_job_rebind_rejects_used_buffers() {
    let pool = CpuPool::start(MappedJob::allocate().unwrap(), None).unwrap();
    let mut bindings = Vec::new();
    for complete in [true, false] {
        let mapped = PrefillWork::allocate().unwrap();
        let context = Context::open(256).unwrap();
        let ctx = context.0.as_ptr();
        mapped.bind(ctx).unwrap();
        let input = [1.0; WIDTH];
        let mut output = [0.0; WIDTH];
        if complete {
            pool.activate_prefill(&mapped);
        }
        let probe =
            unsafe { ffi::qw_prefill_job_probe(ctx, &1, 1, input.as_ptr(), output.as_mut_ptr()) };
        if complete {
            pool.finish_prefill(false);
            status(probe, "first CPU job").unwrap();
            mapped.bind(ctx).unwrap();
            status(
                unsafe { ffi::qw_set_prefill_job(ctx, std::ptr::null_mut(), 0) },
                "detach completed CPU job",
            )
            .unwrap();
        } else {
            assert_eq!(probe, TIMEOUT);
        }
        drop(context);

        let fresh = PrefillWork::allocate().unwrap();
        let other = Context::open(256).unwrap();
        let other_ctx = other.0.as_ptr();
        let result = mapped.bind(other_ctx).map_err(|error| error.to_string());
        if result.is_err() {
            fresh.bind(other_ctx).unwrap();
        }
        bindings.push(result);
    }
    assert_eq!(
        bindings,
        [
            Err("bind prefill job: backend status 1".to_owned()),
            Err("bind prefill job: backend status 1".to_owned())
        ],
        "a different context must reject both completed and pending jobs"
    );
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "owned_job_rebind", "fresh_bindings": bindings.len()})
    );
}

#[test]
#[ignore = "requires exclusive target GPU"]
fn prefill_job_roundtrip() {
    let context = Context::open(4096).unwrap();
    let decode = MappedJob::allocate().unwrap();
    let mapped = PrefillWork::allocate().unwrap();
    let pool = CpuPool::start(decode, None).unwrap();
    mapped.bind(context.0.as_ptr()).unwrap();
    let pack = RowKernel::new(crate::gguf::GgmlType::Q5K, WIDTH).unwrap();
    let mut words = [0; 8 * 292 / 4];

    for counts in [
        vec![],
        vec![1],
        (0..37).map(|i| 1 + i % 8).collect(),
        vec![8; 256],
        vec![16; 256],
    ] {
        let rows = counts.iter().sum::<i32>() as usize;
        let input: Vec<_> = (0..rows * WIDTH)
            .map(|i| ((i * 79 + i / WIDTH * 13) % 701) as f32 / 19.0 - 18.0)
            .collect();
        let mut output = vec![f32::NAN; input.len()];
        pool.activate_prefill(&mapped);
        let start = Instant::now();
        let rc = unsafe {
            ffi::qw_prefill_job_probe(
                context.0.as_ptr(),
                counts.as_ptr(),
                counts.len() as i32,
                input.as_ptr(),
                output.as_mut_ptr(),
            )
        };
        pool.finish_prefill(false);
        status(rc, "prefill job roundtrip").unwrap();
        println!(
            "prefill roundtrip experts={} rows={rows} elapsed_ms={:.3}",
            counts.len(),
            start.elapsed().as_secs_f64() * 1000.0
        );
        for (row, (x, y)) in input
            .chunks_exact(WIDTH)
            .rev()
            .zip(output.chunks_exact(WIDTH))
            .enumerate()
        {
            pack.encode(x, &mut words).unwrap();
            let sum: u32 = words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .map(u32::from)
                .sum();
            assert!(
                y.iter()
                    .enumerate()
                    .all(|(i, &value)| value == (sum + i as u32) as f32)
            );
            if rows == 2048 && row < 64 {
                let packed = mapped.packed_row(row);
                assert!(
                    packed
                        .into_iter()
                        .eq(words.iter().flat_map(|word| word.to_le_bytes())),
                    "canonical Q8_K bytes differ at row {row}"
                );
            }
        }
    }
}

struct Fixture {
    // Fence native producers first. The old CPU job remains owned until all
    // workers complete it even if a diagnostic panics on the host.
    context: Context,
    pool: Option<CpuPool>,
    mapped: Arc<MappedJob>,
}

impl Fixture {
    fn open() -> Self {
        let context = Context::open(4096).unwrap();
        let mapped = MappedJob::allocate().unwrap();
        status(
            unsafe {
                ffi::qw_set_doorbells(context.0.as_ptr(), mapped.pointer(), size_of::<QvJob>())
            },
            "attach mapped job",
        )
        .unwrap();
        let pool = CpuPool::start(Arc::clone(&mapped), None).unwrap();
        pool.activate();
        Self {
            context,
            pool: Some(pool),
            mapped,
        }
    }

    fn probe(&self, readings: &mut [u64]) -> i32 {
        unsafe {
            ffi::qw_doorbell_probe(
                self.context.0.as_ptr(),
                readings.len() as i32,
                readings.as_mut_ptr(),
            )
        }
    }

    fn restart(&mut self) {
        let old = self.pool.take().unwrap();
        old.idle();
        drop(old);
        let new = CpuPool::start(Arc::clone(&self.mapped), None).unwrap();
        new.activate();
        self.pool = Some(new);
    }
}

#[repr(C)]
struct MissObservation {
    output: [f32; WIDTH],
    wait_ns: u64,
    misses: u32,
}

#[test]
#[ignore = "requires original GGUF shards, fixture2100 and exclusive target GPU"]
fn doorbell_one_miss() {
    let model = Arc::new(Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap());
    let weights = unsafe { model.map_weights().unwrap() };
    let plan = Plan::read(&weights).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let layer = 4;
    let pos = 100;
    let selected = trace.u32s(pos, Some(layer), Kind::RoutingIds).unwrap();
    let mixed = floats(&trace, pos, Some(layer), Kind::MixerFfn);
    let reference = floats(&trace, pos, Some(layer), Kind::FfnOut);
    // On failure, destroy the context before releasing mapped job storage.
    let mapped;
    let mut pool;
    let context = Context::open(4096).unwrap();
    mapped = MappedJob::allocate().unwrap();
    pool = Some(CpuPool::start(Arc::clone(&mapped), Some(Arc::clone(&model))).unwrap());
    let ctx = context.0.as_ptr();
    unsafe {
        status(
            ffi::qw_load_dense(ctx, plan.dense.as_ptr(), plan.dense.len() as i32),
            "load dense",
        )
        .unwrap();
        status(
            ffi::qw_slots_configure(ctx, [7, 0, 0].as_ptr()),
            "configure seven hit slots",
        )
        .unwrap();
        for (slot, &expert) in selected.iter().take(7).enumerate() {
            let (_, rows) = plan.reference_slot(layer as usize, expert as usize);
            let [gate, up, down] = rows.map(|row| row.as_ptr().cast());
            status(
                ffi::qw_slot_fill(
                    ctx,
                    layer as i32,
                    expert as i32,
                    slot as i32,
                    gate,
                    up,
                    down,
                ),
                "fill hit slot",
            )
            .unwrap();
        }
        status(ffi::qw_slot_table_publish(ctx), "publish resident slots").unwrap();
        status(
            ffi::qw_set_doorbells(ctx, mapped.pointer(), size_of::<QvJob>()),
            "attach mapped job",
        )
        .unwrap();
    }
    pool.as_ref().unwrap().activate();
    let mut probe = MissObservation {
        output: [0.0; WIDTH],
        wait_ns: 0,
        misses: 0,
    };
    let step = |out: &mut MissObservation| unsafe {
        ffi::qw_op(
            ctx,
            MOE_MISS,
            layer as i32,
            mixed.as_ptr().cast(),
            (out as *mut MissObservation).cast(),
        )
    };
    let validate = |out: &MissObservation| {
        assert_eq!(out.misses, 1);
        assert!(out.wait_ns > 0);
        let relative = diff(&out.output, &reference).0;
        assert!(relative <= 1e-4, "real MoE relL2={relative:.6e}");
    };
    assert_eq!(step(&mut probe), 0);
    validate(&probe);
    let first_us = probe.wait_ns as f64 / 1000.0;
    let expected = probe.output.map(f32::to_bits);
    let mut samples = [0u64; 256];
    for sample in &mut samples {
        assert_eq!(step(&mut probe), 0);
        validate(&probe);
        assert_eq!(probe.output.map(f32::to_bits), expected);
        *sample = probe.wait_ns;
    }
    samples.sort_unstable();
    let median = (samples[127] + samples[128]) as f64 / 2000.0;
    let limit = 1970.0 / 67.507 + 15.0;
    println!(
        "layer=4 pos=100 miss={} samples=256 first_us={first_us:.3} open_wait_median_us={median:.3} limit_us={limit:.3} p99_us={:.3} max_us={:.3} rel_l2={:.6e}",
        selected[7],
        samples[253] as f64 / 1000.0,
        samples[255] as f64 / 1000.0,
        diff(&probe.output, &reference).0,
    );
    pool.as_ref().unwrap().set_cpu_test_mode(1);
    assert_eq!(step(&mut probe), TIMEOUT);
    let old = pool.take().unwrap();
    old.idle();
    drop(old);
    let next = CpuPool::start(Arc::clone(&mapped), Some(Arc::clone(&model))).unwrap();
    next.activate();
    pool = Some(next);
    assert_eq!(step(&mut probe), 0);
    validate(&probe);
    assert_eq!(probe.output.map(f32::to_bits), expected);
    pool.as_ref().unwrap().idle();
    assert!(median <= limit);
}

#[test]
#[ignore = "requires exclusive RTX Ada device and six physical P-cores"]
fn doorbell_roundtrip() {
    let fixture = Fixture::open();
    let info = crate::runtime::device_info().unwrap();
    println!("primary_schedule={}", info["context_schedule"]);
    assert_eq!(info["context_schedule"], 1);
    let mut warm = vec![0; 1024];
    assert_eq!(fixture.probe(&mut warm), 0);
    let mut readings = vec![0; 10_000];
    assert_eq!(fixture.probe(&mut readings), 0);
    assert!(readings.iter().all(|&ns| ns > 0));
    readings.sort_unstable();
    let median = (readings[4999] + readings[5000]) as f64 / 2000.0;
    println!(
        "samples=10000 mapped_roundtrip_us={median:.3} p99_us={:.3} max_us={:.3}",
        readings[9899] as f64 / 1000.0,
        readings[9999] as f64 / 1000.0,
    );
    assert!(median <= 10.0);
}

#[test]
#[ignore = "requires exclusive RTX Ada device and six physical P-cores"]
fn doorbell_stall() {
    let mut fixture = Fixture::open();
    fixture.pool.as_ref().unwrap().set_cpu_test_mode(1);
    let start = Instant::now();
    let mut timed = [0; 1];
    assert_eq!(fixture.probe(&mut timed), TIMEOUT);
    let host_ms = 1000.0 * start.elapsed().as_secs_f64();
    println!("wait_elapsed_ns={} host_elapsed_ms={host_ms:.3}", timed[0]);
    assert!((50_000_000..100_000_000).contains(&timed[0]));
    assert!((49.0..1000.0).contains(&host_ms));
    fixture.restart();
    let mut replay = [0; 2];
    // Both the repeated exchange and its successor verify their full job data.
    assert_eq!(fixture.probe(&mut replay), 0);
    assert!(replay.iter().all(|&value| value > 0));
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "cpu_delay", "confirmed": replay.len()})
    );
}

#[test]
#[ignore = "requires exclusive RTX Ada device and six physical P-cores"]
fn doorbell_panic() {
    let mut fixture = Fixture::open();
    fixture.pool.as_ref().unwrap().set_cpu_test_mode(2);
    let mut reported = [0; 1];
    assert_eq!(fixture.probe(&mut reported), CPU_FAILURE);
    assert!((1..50_000_000).contains(&reported[0]));
    fixture.restart();
    assert_eq!(fixture.probe(&mut reported), 0);
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"fault": "cpu_failure", "confirmed": reported.len()})
    );
}
