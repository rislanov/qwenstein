use super::{test_ops::*, *};
use crate::{
    embedding::{STREAM_WIDTH, WIDTH, rms_scale, sigmoid},
    gguf::{GgmlType, Model},
    ple_hash::row_ids,
    runtime::{
        plan::Role,
        trace::{Kind, Trace},
    },
};
use std::{fs::File, io::BufReader};

const RANK: usize = 256;
const HC: i32 = 1;
const EMBED: i32 = 2;
const PLE: i32 = 3;
const HC_POST: i32 = 4;
const HC_TIMING: i32 = 5;

#[repr(C)]
struct TokenInput {
    token: u32,
    position: u32,
    embedding: [u8; 1408],
    ple: [[u8; 72]; 16],
}

#[repr(C)]
struct PleInput {
    token: TokenInput,
    residual: [f32; STREAM_WIDTH],
}

#[repr(C)]
struct HcObservation {
    mixed: [f32; WIDTH],
    write_gate: [f32; 4],
}

#[repr(C)]
#[derive(Default)]
struct HcTiming {
    whole_us: f32,
    phase_us: [f32; 5],
}

#[repr(C)]
struct PostInput {
    residual: [f32; STREAM_WIDTH],
    output: [f32; WIDTH],
    write_gate: [f32; 4],
}

fn reference(plan: &Plan<'_>, layer: i32, ffn: bool, input: &[f32]) -> Vec<f32> {
    use Role::*;
    let (norm, down, up) = if layer < 0 {
        (HeadNorm, HeadDown, HeadUp)
    } else if ffn {
        (FfnNorm, FfnDown, FfnUp)
    } else {
        (AttnNorm, AttnDown, AttnUp)
    };
    let norm = tensor(plan, layer, norm);
    let mut normalized = vec![0.0f32; STREAM_WIDTH];
    for (s, stream) in input.chunks_exact(WIDTH).enumerate() {
        let scale = rms_scale(stream);
        for (i, &x) in stream.iter().enumerate() {
            let index = s * WIDTH + i;
            let gamma = f32::from_le_bytes(norm[4 * index..4 * index + 4].try_into().unwrap());
            normalized[index] = (x * scale) * gamma;
        }
    }
    let low = gemv64(GgmlType::Q8_0, tensor(plan, layer, down), &normalized);
    let act: Vec<_> = low[..RANK]
        .iter()
        .map(|&x| {
            let x = x * 0.25;
            x * sigmoid(x)
        })
        .collect();
    let gates = gemv64(GgmlType::Q8_0, tensor(plan, layer, up), &act);
    (0..WIDTH)
        .map(|i| {
            let mut mixed = 0.0;
            for s in 0..4 {
                let j = s * WIDTH + i;
                mixed += normalized[j] * sigmoid(gates[j]);
            }
            mixed * 0.25
        })
        .collect()
}

#[test]
#[ignore = "requires original shards, fixture2100 trace and exclusive RTX Ada device"]
fn op_hc_matches_trace() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let plan = Plan::read(&weights).unwrap();
    for (layer, planes) in plan.experts.into_iter().enumerate() {
        for (actual, kind) in planes.into_iter().zip(["gate", "up", "down"]) {
            let name = format!("blk.{layer}.ffn_{kind}_exps.weight");
            let (_, expected) = weights.get(&name).unwrap();
            assert!(std::ptr::eq(actual, expected), "{name}");
        }
    }
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let mut failures = Vec::new();
    for pos in [0, 1, 2, 100, 2050, 2051, 2099] {
        for layer in [0, 3, 4, 38, 39] {
            for ffn in [false, true] {
                let layer_id = Some(layer);
                let (source, mix_kind, write_gate_kind, output_kind, post_kind) = if ffn {
                    (
                        floats(&trace, pos, layer_id, Kind::AttnResid),
                        Kind::MixerFfn,
                        Kind::MixerFfnInject,
                        Kind::FfnOut,
                        Kind::Resid,
                    )
                } else {
                    let source = if layer == 0 {
                        floats(&trace, pos, None, Kind::Embedding)
                    } else {
                        floats(&trace, pos, Some(layer - 1), Kind::Resid)
                    };
                    (
                        source,
                        Kind::MixerAttn,
                        Kind::MixerAttnInject,
                        Kind::AttnOut,
                        Kind::AttnResid,
                    )
                };
                let residual: [f32; STREAM_WIDTH] = source.try_into().unwrap();
                let site = (2 * layer) as i32 + i32::from(ffn);
                let mut actual = HcObservation {
                    mixed: [0.0; WIDTH],
                    write_gate: [0.0; 4],
                };
                op(&session, HC, site, &residual, &mut actual);
                let captured = floats(&trace, pos, layer_id, mix_kind);
                let ref64 = reference(&session.plan, layer as i32, ffn, &residual);
                let candidate_error = diff(&actual.mixed, &ref64).0;
                let reference_error = diff(&captured, &ref64).0;
                let cos = dot(&actual.mixed, &captured)
                    / (dot(&actual.mixed, &actual.mixed) * dot(&captured, &captured)).sqrt();
                let write_gate = floats(&trace, pos, layer_id, write_gate_kind);
                let write_gate_error = diff(&actual.write_gate, &write_gate);
                println!(
                    "pos={pos} site={site} cos={cos:.9} ref64_reference={reference_error:.4e} ref64_candidate={candidate_error:.4e} write_gate_rel={:.4e} write_gate_max={:.4e}",
                    write_gate_error.0, write_gate_error.1,
                );
                if !(cos >= 0.9999 && candidate_error <= reference_error * 1.5 + 1e-6) {
                    failures.push((pos, site, "pre projection"));
                }
                if !nonlinearity_passes(&actual.write_gate, &write_gate) {
                    failures.push((pos, site, "write_gate"));
                }
                if pos == 2099 {
                    let mut timing = HcTiming::default();
                    op(&session, HC_TIMING, site, &residual, &mut timing);
                    println!(
                        "site={site} hc_pre_gpu_us={:.3} phase_gpu_us={:?}",
                        timing.whole_us, timing.phase_us
                    );
                    if !(timing.whole_us > 0.0 && timing.whole_us <= 15.0) {
                        failures.push((pos, site, "timing"));
                    }
                }
                let input = PostInput {
                    residual,
                    output: floats(&trace, pos, layer_id, output_kind)
                        .try_into()
                        .unwrap(),
                    write_gate: write_gate.try_into().unwrap(),
                };
                let mut post = [0.0; STREAM_WIDTH];
                op(&session, HC_POST, site, &input, &mut post);
                if !nonlinearity_passes(&post, &floats(&trace, pos, layer_id, post_kind)) {
                    failures.push((pos, site, "post"));
                }
            }
        }
    }
    let residual: [f32; STREAM_WIDTH] = floats(&trace, 2099, Some(39), Kind::Resid)
        .try_into()
        .unwrap();
    let mut head = HcObservation {
        mixed: [0.0; WIDTH],
        write_gate: [f32::NAN; 4],
    };
    op(&session, HC, 80, &residual, &mut head);
    assert_eq!(head.write_gate, [0.0; 4]);
    let ref64 = reference(&session.plan, -1, false, &residual);
    let cos =
        dot(&head.mixed, &ref64) / (dot(&head.mixed, &head.mixed) * dot(&ref64, &ref64)).sqrt();
    assert!(cos >= 0.9999, "head cos={cos}");
    let mut timing = HcTiming::default();
    op(&session, HC_TIMING, 80, &residual, &mut timing);
    println!(
        "site=80 hc_pre_gpu_us={:.3} phase_gpu_us={:?}",
        timing.whole_us, timing.phase_us
    );
    if !(timing.whole_us > 0.0 && timing.whole_us <= 15.0) {
        failures.push((2099, 80, "timing"));
    }
    assert!(failures.is_empty(), "D.1 failures: {failures:?}");
}

#[test]
#[ignore = "requires original shards, fixture2100 trace and exclusive RTX Ada device"]
fn op_embed_ple() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let ids: Vec<u32> = serde_json::from_reader(BufReader::new(
        File::open(env_path("QWEN_TRACE_IDS")).unwrap(),
    ))
    .unwrap();
    let (embedding, ple) = session.host_embeddings();
    let mut previous = [None; 2];
    for pos in 0..=100 {
        let token = ids[pos as usize];
        let get_row = |index: u32, bytes: usize| {
            let start = index as usize * bytes;
            start..start + bytes
        };
        let rows = row_ids(token, previous).unwrap();
        previous = [Some(token), previous[0]];
        let input = TokenInput {
            token,
            position: pos,
            embedding: embedding[get_row(token, 1408)].try_into().unwrap(),
            ple: rows.map(|id| ple[get_row(id, 72)].try_into().unwrap()),
        };
        let mut actual = [0.0; STREAM_WIDTH];
        let sample = matches!(pos, 0..=3 | 100);
        if sample {
            op(&session, EMBED, 0, &input, &mut actual);
            let expected = floats(&trace, pos, None, Kind::Embedding);
            assert!(
                nonlinearity_passes(&actual, &expected),
                "pos {pos}: embedding {:?}",
                diff(&actual, &expected)
            );
        }
        let input = PleInput {
            token: input,
            residual: floats(&trace, pos, Some(0), Kind::Resid)
                .try_into()
                .unwrap(),
        };
        op(&session, PLE, 1, &input, &mut actual);
        if sample {
            let expected = floats(&trace, pos, None, Kind::PleResidual);
            let (rel, max) = diff(&actual, &expected);
            println!("pos={pos} ple_rel={rel:.4e} ple_max={max:.4e}");
            assert!(nonlinearity_passes(&actual, &expected), "pos {pos}: PLE");
        }
    }
}
