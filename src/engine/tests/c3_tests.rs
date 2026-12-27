use super::{test_ops::*, *};
use crate::{
    embedding::{Rows, WIDTH},
    gated_delta::{DeltaInput, DeltaState, DeltaWeights, QKV_WIDTH, VALUE_WIDTH},
    gguf::{GgmlType, Model},
    quant::{CpuOps, RowKernel},
    runtime::{
        plan::Role,
        trace::{Kind, Trace},
    },
};

const GDN_STEP: i32 = 20;
const GDN_TIMING: i32 = 21;
const GDN_DUMP: i32 = 22;
const GDN_PACK: i32 = 23;
const GDN_CHUNK_ONE: i32 = 24;
const GDN_CHUNK_COMPARE: i32 = 25;

#[repr(C)]
struct ChunkInput {
    mixed: *const f32,
    warm: u32,
    rows: u32,
}

#[derive(Default)]
#[repr(C)]
struct ChunkObservation {
    cosine: f64,
    rel_chunk: f64,
    rel_scalar: f64,
    state_rel: f64,
    next_cosine: f64,
    next_rel: f64,
    rel_between: f64,
    ring_exact: u32,
    cursor_exact: u32,
}

#[repr(C)]
struct GdnObservation {
    qkvz: [f32; QKV_WIDTH + VALUE_WIDTH],
    beta_alpha: [f32; 64],
    filtered: [f32; QKV_WIDTH],
    core: [f32; VALUE_WIDTH],
    activated: [f32; VALUE_WIDTH],
    first_matrix_row: [f32; 128],
    oldest: u32,
}

fn f32_weight(plan: &Plan<'_>, layer: i32, role: Role) -> Vec<f32> {
    tensor(plan, layer, role)
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn first_ref64(plan: &Plan<'_>, layer: i32, x: &[f32]) -> Vec<f32> {
    use Role::*;
    let conv = f32_weight(plan, layer, GdnConv);
    let dt = f32_weight(plan, layer, GdnDt);
    let coeff = f32_weight(plan, layer, GdnA);
    let norm = f32_weight(plan, layer, GdnNorm);
    let qkvz = gemv64(GgmlType::Q8_0, tensor(plan, layer, GdnQkvGate), x);
    let ba = gemv64(GgmlType::Q8_0, tensor(plan, layer, GdnBetaAlpha), x);
    let mut recurrent = DeltaState::default();
    let mut hidden = [0.0; VALUE_WIDTH];
    recurrent.step(
        &DeltaWeights {
            convolution: conv.as_slice().try_into().unwrap(),
            decay_bias: dt.as_slice().try_into().unwrap(),
            decay_coefficient: coeff.as_slice().try_into().unwrap(),
            output_norm: norm.as_slice().try_into().unwrap(),
            epsilon: 1e-6,
        },
        DeltaInput {
            qkv: qkvz[..QKV_WIDTH].try_into().unwrap(),
            output_gate: qkvz[QKV_WIDTH..].try_into().unwrap(),
            beta: ba[..32].try_into().unwrap(),
            alpha: ba[32..].try_into().unwrap(),
        },
        &mut hidden,
    );
    gemv64(GgmlType::Q8_0, tensor(plan, layer, GdnOut), &hidden)
}

#[test]
#[ignore = "requires original GGUF shards, the fixture2100 trace and exclusive target GPU"]
fn op_gdn_spike() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let x: [f32; WIDTH] = floats(&trace, 0, Some(0), Kind::MixerAttn)
        .try_into()
        .unwrap();
    let captured = floats(&trace, 0, Some(0), Kind::AttnOut);
    let reference = first_ref64(&session.plan, 0, &x);
    let mut actual = [0.0; WIDTH];
    op(&session, GDN_STEP, 0, &x, &mut actual);
    let cos = dot(&actual, &captured) / (dot(&actual, &actual) * dot(&captured, &captured)).sqrt();
    let old = diff(&captured, &reference).0;
    let new = diff(&actual, &reference).0;
    println!("layer=0 pos=0 cos={cos:.9} ref64_reference={old:.6e} ref64_candidate={new:.6e}");
    assert!(cos >= 0.9999 && new <= 1.5 * old + 1e-6);
}

#[test]
#[ignore = "requires original GGUF shards, the fixture2100 trace and exclusive target GPU"]
fn gdn_chunk_one_spike() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let x: [f32; WIDTH] = floats(&trace, 0, Some(0), Kind::MixerAttn)
        .try_into()
        .unwrap();
    let scalar = floats(&trace, 0, Some(0), Kind::AttnOut);
    let reference = first_ref64(&session.plan, 0, &x);
    let mut chunk = [0.0; WIDTH];
    op(&session, GDN_CHUNK_ONE, 0, &x, &mut chunk);
    let cosine = dot(&chunk, &scalar) / (dot(&chunk, &chunk) * dot(&scalar, &scalar)).sqrt();
    let base = diff(&scalar, &reference).0;
    let error = diff(&chunk, &reference).0;
    println!(
        "E4 spike layer=0 pos=0 C=1 cosine={cosine:.9} ref64_reference={base:.9} ref64_chunk={error:.9}"
    );
    assert!(cosine >= 0.9999 && error <= 1.5 * base + 1e-6);
}

#[test]
#[ignore = "requires original GGUF shards, the fixture2100 trace and exclusive target GPU"]
fn gdn_chunked_vs_scan() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let mut failed = Vec::new();
    for layer in [0, 38] {
        let mut mixed = Vec::with_capacity(4196 * WIDTH);
        for at in 0..4196 {
            mixed.extend(floats(&trace, at % 2100, Some(layer), Kind::MixerAttn));
        }
        for warm in [0, 100] {
            for rows in [1, 3, 63, 64, 65, 512, 4096] {
                let input = ChunkInput {
                    mixed: mixed.as_ptr(),
                    warm,
                    rows,
                };
                let mut result = ChunkObservation::default();
                op(
                    &session,
                    GDN_CHUNK_COMPARE,
                    layer as i32,
                    &input,
                    &mut result,
                );
                println!(
                    "layer={layer} warm={warm} T={rows} cosine={:.10} rel_chunk={:.8e} rel_scalar={:.8e} state_rel={:.8e} ring={} cursor={} next_cosine={:.10} next_rel={:.8e} rel_between={:.8e}",
                    result.cosine,
                    result.rel_chunk,
                    result.rel_scalar,
                    result.state_rel,
                    result.ring_exact,
                    result.cursor_exact,
                    result.next_cosine,
                    result.next_rel,
                    result.rel_between
                );
                if !(result.cosine >= 0.9999
                    && result.rel_chunk <= 1.5 * result.rel_scalar + 1e-6
                    && result.state_rel <= 1e-3
                    && result.ring_exact == 1
                    && result.cursor_exact == 1
                    && result.next_cosine >= 0.9999
                    && result.next_rel <= 1e-3)
                {
                    failed.push((layer, warm, rows));
                }
            }
        }
    }
    assert!(failed.is_empty(), "gdn chunk cases failed {failed:?}");
}

#[test]
#[ignore = "requires original GGUF shards, the fixture2100 trace and exclusive target GPU"]
fn op_gdn_pack_matches_avx2() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let encoder = RowKernel::new(GgmlType::Q8_0, WIDTH).unwrap();
    let mut scratch = [0u32; WIDTH / 2];
    let mut packed = [0u8; WIDTH / 32 * 36];
    let mut boundary = [0.0; WIDTH];
    boundary[32..38].copy_from_slice(&[127.0, 0.5, 1.5, -0.5, -1.5, -127.0]);
    boundary[64] = f32::from_bits(0x3f8147ae);
    boundary[65] = f32::from_bits(0x3b824c47);
    boundary[96] = 127.0 * 2.0f32.powi(-23);
    boundary[128] = 127.0 * 65504.0;
    let real = [(0, 3), (38, 78)].map(|(layer, position)| {
        let values = floats(&trace, position, Some(layer), Kind::MixerAttn);
        <[f32; WIDTH]>::try_from(values).unwrap()
    });
    for (case, x) in real.iter().chain([&boundary]).enumerate() {
        let expected = encoder.encode(x, &mut scratch).unwrap();
        op(&session, GDN_PACK, 0, x, &mut packed);
        for (block, (gpu, cpu)) in packed
            .chunks_exact(36)
            .zip(expected.as_bytes().chunks_exact(34))
            .enumerate()
        {
            assert_eq!(&gpu[..2], &cpu[..2], "case {case} block {block} scale");
            assert_eq!(&gpu[2..4], &[0, 0]);
            assert_eq!(&gpu[4..], &cpu[2..], "case {case} block {block} codes");
        }
    }
    println!("AVX2 Q8_0 exact scales and codes on two real and one boundary input");
}

#[test]
#[ignore = "requires original GGUF shards, the full fixture2100 trace and exclusive target GPU"]
fn op_gdn_sequence() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let cpu = CpuOps::new().unwrap();
    let mut failures = Vec::new();
    for layer in [0, 38] {
        use Role::*;
        let conv = f32_weight(&session.plan, layer, GdnConv);
        let dt = f32_weight(&session.plan, layer, GdnDt);
        let coeff = f32_weight(&session.plan, layer, GdnA);
        let norm = f32_weight(&session.plan, layer, GdnNorm);
        let params = DeltaWeights {
            convolution: conv.as_slice().try_into().unwrap(),
            decay_bias: dt.as_slice().try_into().unwrap(),
            decay_coefficient: coeff.as_slice().try_into().unwrap(),
            output_norm: norm.as_slice().try_into().unwrap(),
            epsilon: 1e-6,
        };
        let qkv_projection = Rows::load(
            &weights,
            &format!("blk.{layer}.attn_qkv_gate.weight"),
            WIDTH,
            QKV_WIDTH + VALUE_WIDTH,
        )
        .unwrap();
        let controls_projection = Rows::load(
            &weights,
            &format!("blk.{layer}.ssm_beta_alpha.weight"),
            WIDTH,
            64,
        )
        .unwrap();
        let output_weight = tensor(&session.plan, layer, GdnOut);
        let cpu_out = Rows::load(
            &weights,
            &format!("blk.{layer}.ssm_out.weight"),
            VALUE_WIDTH,
            WIDTH,
        )
        .unwrap();
        let mut recurrent = DeltaState::default();
        let mut cpu_state = vec![0.0; DeltaState::CHECKPOINT_WORDS];
        let mut device = Box::new(GdnObservation {
            qkvz: [0.0; QKV_WIDTH + VALUE_WIDTH],
            beta_alpha: [0.0; 64],
            filtered: [0.0; QKV_WIDTH],
            core: [0.0; VALUE_WIDTH],
            activated: [0.0; VALUE_WIDTH],
            first_matrix_row: [0.0; 128],
            oldest: 0,
        });
        let mut qkvz = vec![0.0; QKV_WIDTH + VALUE_WIDTH];
        let mut ba = [0.0; 64];
        let mut hidden = [0.0; VALUE_WIDTH];
        let mut scratch = [0; WIDTH / 2];
        let mut output_scratch = [0; VALUE_WIDTH / 2];
        let mut cpu_own_out = [0.0; WIDTH];
        let mut cpu_device_out = [0.0; WIDTH];
        let mut actual = [0.0; WIDTH];
        let mut early = 0.0;
        let mut late = 0.0;
        for pos in 0..=2099 {
            let layer_id = Some(layer as u32);
            let x: [f32; WIDTH] = floats(&trace, pos, layer_id, Kind::MixerAttn)
                .try_into()
                .unwrap();
            op(&session, GDN_STEP, layer, &x, &mut actual);
            qkv_projection.project(&x, &mut qkvz, &mut scratch).unwrap();
            controls_projection
                .project(&x, &mut ba, &mut scratch)
                .unwrap();
            let input = DeltaInput {
                qkv: qkvz[..QKV_WIDTH].try_into().unwrap(),
                output_gate: qkvz[QKV_WIDTH..].try_into().unwrap(),
                beta: ba[..32].try_into().unwrap(),
                alpha: ba[32..].try_into().unwrap(),
            };
            recurrent.step_pinned(&params, input, &mut hidden, &cpu);
            if !matches!(pos, 0..=3 | 100 | 1000 | 2099) {
                continue;
            }

            // Use the same input-oriented CPU GDN recurrence and project its
            // pre-matvec vector with original dequantized weights in FP64.
            let reference = gemv64(GgmlType::Q8_0, output_weight, &hidden);
            let captured = floats(&trace, pos, layer_id, Kind::AttnOut);
            op(&session, GDN_DUMP, layer, &x, device.as_mut());
            let oldest = recurrent.capture_checkpoint(&mut cpu_state);
            assert_eq!(device.oldest as usize, oldest);
            cpu_out
                .project(&hidden, &mut cpu_own_out, &mut output_scratch)
                .unwrap();
            cpu_out
                .project(&device.activated, &mut cpu_device_out, &mut output_scratch)
                .unwrap();
            let cos = dot(&actual, &captured)
                / (dot(&actual, &actual) * dot(&captured, &captured)).sqrt();
            let old = diff(&captured, &reference).0;
            let new = diff(&actual, &reference).0;
            let trace_rel = diff(&actual, &captured).0;
            println!(
                "layer={layer} pos={pos} cos={cos:.9} trace_rel={trace_rel:.6e} ref64_reference={old:.6e} ref64_candidate={new:.6e}"
            );
            println!(
                "layer={layer} pos={pos} qkv_rel={:.6e} ba_rel={:.6e} state_row_rel={:.6e} active_rel={:.6e} same_active_projection_rel={:.6e} cpu_trace_rel={:.6e}",
                diff(&device.qkvz, &qkvz).0,
                diff(&device.beta_alpha, &ba).0,
                diff(&device.first_matrix_row, &cpu_state[..128]).0,
                diff(&device.activated, &hidden).0,
                diff(&actual, &cpu_device_out).0,
                diff(&cpu_own_out, &captured).0,
            );
            if !(cos >= 0.9999 && new <= 1.5 * old + 1e-6) {
                failures.push((layer, pos, "projection"));
            }
            if pos == 3 {
                early = trace_rel;
            }
            if pos == 2099 {
                late = trace_rel;
            }
        }
        if late > 2.0 * early {
            failures.push((layer, 2099, "drift"));
        }
        let x: [f32; WIDTH] = floats(&trace, 2099, Some(layer as u32), Kind::MixerAttn)
            .try_into()
            .unwrap();
        let mut us = 0.0f32;
        op(&session, GDN_TIMING, layer, &x, &mut us);
        println!(
            "layer={layer} gdn_and_post_us={us:.3} late_to_early={:.5}",
            late / early
        );
        if !(us > 0.0 && us <= 110.0) {
            failures.push((layer, 2099, "layer timing"));
        }
    }
    assert!(failures.is_empty(), "C3 failures: {failures:?}");
}
