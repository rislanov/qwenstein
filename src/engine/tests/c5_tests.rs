use super::{test_ops::*, *};
use crate::{
    embedding::{WIDTH, sigmoid},
    gguf::{GgmlType, Model},
    quant::{RoutedActivation, RowKernel},
    runtime::{
        plan::Role,
        trace::{Kind, Trace},
    },
};

const MOE_ROUTE: i32 = 10;
const MOE_Q8K: i32 = 11;
const MOE_HITS: i32 = 12;
const MOE_INDEXED_CHECK: i32 = 13;

#[derive(Default)]
#[repr(C)]
struct RouteObservation {
    expert: [u16; 8],
    weight: [f32; 8],
    slot: [i32; 8],
    missed: [u16; 8],
    n_miss: u32,
    boundary_gap: f32,
}

#[repr(C)]
struct MoeObservation {
    output: [f32; WIDTH],
    route_us: f32,
    hit_us: f32,
}

#[repr(C)]
struct IndexedComparison {
    interleaved: [[[f32; WIDTH]; 8]; 3],
    contiguous: [[[f32; WIDTH]; 8]; 3],
}

fn branch64(planes: [&[u8]; 3], up_kind: GgmlType, down_kind: GgmlType, x: &[f32]) -> Vec<f32> {
    let gate = gemv64(up_kind, planes[0], x);
    let mut up = gemv64(up_kind, planes[1], x);
    for (v, g) in up.iter_mut().zip(gate) {
        *v *= g * sigmoid(g);
    }
    gemv64(down_kind, planes[2], &up)
}

fn ffn64(plan: &Plan<'_>, x: &[f32], ids: &[u32], route_weights: &[f32]) -> Vec<f32> {
    use Role::*;
    let layer = 4;
    let logit = gemv64(GgmlType::F32, tensor(plan, layer, SharedRouter), x)[0];
    let shared = [SharedGate, SharedUp, SharedDown].map(|role| tensor(plan, layer, role));
    let mut output = vec![0.0; WIDTH];
    for (&id, &weight) in ids.iter().zip(route_weights) {
        let (_, expert) = plan.reference_slot(layer as usize, id as usize);
        let expert = branch64(expert, GgmlType::Iq4Xs, GgmlType::Q5K, x);
        for (y, e) in output.iter_mut().zip(expert) {
            *y += weight * e;
        }
    }
    for (y, value) in output
        .iter_mut()
        .zip(branch64(shared, GgmlType::Q8_0, GgmlType::Q8_0, x))
    {
        *y += sigmoid(logit) * value;
    }
    output
}

fn check_packing(
    session: &Session<'_>,
    cpu: &mut RoutedActivation,
    kernel: &RowKernel,
    layer: i32,
    x: &[f32; WIDTH],
) {
    let mut packed = [0xB5; 2336];
    op(session, MOE_Q8K, layer, x, &mut packed);
    cpu.prepare(kernel, x).unwrap();
    let cpu_bytes = cpu.view();
    if packed.as_slice() != cpu_bytes.as_bytes() {
        let offset = packed
            .iter()
            .zip(cpu_bytes.as_bytes())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "Q8_K first differing byte {offset}: GPU {}, CPU {}",
            packed[offset],
            cpu_bytes.as_bytes()[offset]
        );
    }
}

#[test]
#[ignore = "requires original shards, fixture2100 trace and exclusive RTX Ada device"]
fn op_moe_matches_trace() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let mut cpu = RoutedActivation::default();
    let kernel = RowKernel::new(GgmlType::Iq4Xs, WIDTH).unwrap();
    let mut failures = Vec::new();

    for pos in [0, 100, 2099] {
        for layer in [0, 4, 38, 39] {
            let layer_id = Some(layer);
            let x: [f32; WIDTH] = floats(&trace, pos, layer_id, Kind::MixerFfn)
                .try_into()
                .unwrap();
            let mut r = RouteObservation::default();
            op(&session, MOE_ROUTE, layer as i32, &x, &mut r);
            let ids = trace.u32s(pos, layer_id, Kind::RoutingIds).unwrap();
            let w = floats(&trace, pos, layer_id, Kind::RoutingWeights);
            let actual_ids = r.expert.map(u32::from);
            let mut actual_sorted = actual_ids;
            actual_sorted.sort_unstable();
            let mut expected_sorted = ids.clone();
            expected_sorted.sort_unstable();
            assert_eq!(
                actual_sorted.windows(2).filter(|ab| ab[0] == ab[1]).count(),
                0
            );
            if actual_sorted.as_slice() == expected_sorted.as_slice() {
                let ordered: Vec<_> = actual_ids
                    .iter()
                    .map(|id| w[ids.iter().position(|want| id == want).unwrap()])
                    .collect();
                if !nonlinearity_passes(&r.weight, &ordered) {
                    failures.push((pos, layer, "route weights"));
                }
            } else if !(r.boundary_gap >= 0.0 && r.boundary_gap < 1e-4) {
                failures.push((pos, layer, "route ids"));
            }
            let misses = if layer < 15 { 0 } else { 8 };
            assert_eq!(r.n_miss, misses);
            if misses == 0 {
                for (&id, &slot) in r.expert.iter().zip(&r.slot) {
                    assert_eq!(
                        slot,
                        session.plan.reference_slot(layer as usize, id as usize).0
                    );
                }
            } else {
                assert_eq!(r.missed, r.expert);
                assert_eq!(r.slot, [-1; 8]);
            }
            check_packing(&session, &mut cpu, &kernel, layer as i32, &x);
            println!(
                "pos={pos} layer={layer} expert={:?} boundary={:.6e} misses={misses}",
                r.expert, r.boundary_gap
            );
            if layer == 4 {
                let mut gpu = MoeObservation {
                    output: [0.0; WIDTH],
                    route_us: 0.0,
                    hit_us: 0.0,
                };
                op(&session, MOE_HITS, layer as i32, &x, &mut gpu);
                let captured = floats(&trace, pos, layer_id, Kind::FfnOut);
                let ref64 = ffn64(&session.plan, &x, &ids, &w);
                let want = diff(&captured, &ref64).0;
                let got = diff(&gpu.output, &ref64).0;
                let cos = dot(&captured, &gpu.output)
                    / (dot(&captured, &captured) * dot(&gpu.output, &gpu.output)).sqrt();
                println!(
                    "pos={pos} layer={layer} ref64_reference={want:.6e} ref64_candidate={got:.6e} cos={cos:.9} route_us={:.3} hits_us={:.3}",
                    gpu.route_us, gpu.hit_us,
                );
                if !(cos >= 0.9999 && got <= 1.5 * want + 1e-6) {
                    failures.push((pos, layer, "FFN projection"));
                }
                if !(gpu.route_us > 0.0
                    && gpu.route_us <= 9.0
                    && gpu.hit_us > 0.0
                    && gpu.hit_us <= 50.0)
                {
                    failures.push((pos, layer, "timing"));
                }
            }
        }
    }

    let mut edge = [0.0; WIDTH];
    edge[256..258].copy_from_slice(&[1.0, -1.0]);
    edge[512..514].copy_from_slice(&[-1.0, 1.0]);
    let ties = [
        127.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        f32::from_bits(1.5f32.to_bits() - 1),
        f32::from_bits(1.5f32.to_bits() + 1),
    ];
    edge[768..768 + ties.len()].copy_from_slice(&ties);
    edge[1024..1027].copy_from_slice(&[1e-35, -1e-35, 1e-38]);
    edge[1280] = 127.0 * 2.0_f32.powi(-26);
    edge[1536] = -127.0 * 2.0_f32.powi(17);
    check_packing(&session, &mut cpu, &kernel, 4, &edge);
    assert!(failures.is_empty(), "C5 failures {failures:?}");
}

#[test]
#[ignore = "requires the original GGUF and exclusive target GPU"]
fn op_moe_indexed_slots_match_a2() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let plan = Plan::read(&weights).unwrap();
    let context = Context::open(4096).unwrap();
    let ctx = context.0.as_ptr();
    // Each plane borrows a validated original range in the retained GGUF maps.
    unsafe {
        status(
            ffi::qw_load_dense(ctx, plan.dense.as_ptr(), plan.dense.len() as i32),
            "load dense",
        )
        .unwrap();
        status(
            ffi::qw_slots_configure(ctx, [2, 2, 2].as_ptr()),
            "configure test slots",
        )
        .unwrap();
        for layer in [4, 20, 35] {
            for (slot, expert) in [(0, 7), (1, 13)] {
                let (_, planes) = plan.reference_slot(layer, expert);
                let [gate, up, down] = planes.map(|plane| plane.as_ptr().cast());
                status(
                    ffi::qw_slot_fill(ctx, layer as i32, expert as i32, slot, gate, up, down),
                    "fill test slot",
                )
                .unwrap();
            }
        }
        status(ffi::qw_slot_table_publish(ctx), "publish test slots").unwrap();
    }
    let session = Session {
        initial_rows: [0; 12],
        live: None,
        context,
        plan,
        generation: None,
    };
    // The first element gives each 256-value block exact positive scale one.
    let x: [f32; WIDTH] = std::array::from_fn(|i| {
        if i % 256 == 0 {
            -127.0
        } else {
            ((i * 37 + i / 256 * 11) % 235) as f32 - 110.0
        }
    });
    for layer in [4, 20, 35] {
        let mut result = Box::new(IndexedComparison {
            interleaved: [[[0.0; WIDTH]; 8]; 3],
            contiguous: [[[0.0; WIDTH]; 8]; 3],
        });
        op(&session, MOE_INDEXED_CHECK, layer, &x, result.as_mut());
        let mut min_cos = 1.0f64;
        let mut largest_diff = 0.0f32;
        let slots = [
            Some(13),
            None,
            Some(7),
            Some(13),
            Some(7),
            None,
            Some(13),
            Some(7),
        ];
        for plane in 0..3 {
            let down = plane == 2;
            let rows = if down { WIDTH } else { 512 };
            let kind = match (layer, down) {
                (4, false) => GgmlType::Iq4Xs,
                (20, false) => GgmlType::Q4K,
                (35, true) => GgmlType::Q6K,
                _ => GgmlType::Q5K,
            };
            for (rank, expert) in slots.into_iter().enumerate() {
                let actual = &result.interleaved[plane][rank][..rows];
                let original = &result.contiguous[plane][rank][..rows];
                let Some(expert) = expert else {
                    assert!(actual.iter().chain(original).all(|&value| value == 0.0));
                    continue;
                };
                let block = (rank % 7) * 256;
                let input = if down { &x[block..block + 512] } else { &x };
                let (_, planes) = session.plan.reference_slot(layer as usize, expert);
                let ref64 = gemv64(kind, planes[plane], input);
                let original_rel = diff(original, &ref64).0;
                let actual_rel = diff(actual, &ref64).0;
                let cos =
                    dot(actual, original) / (dot(actual, actual) * dot(original, original)).sqrt();
                min_cos = min_cos.min(cos);
                largest_diff = largest_diff.max(diff(actual, original).1);
                assert!(
                    cos >= 0.9999 && actual_rel <= 1.5 * original_rel + 1e-6,
                    "layer={layer} plane={plane} rank={rank} cos={cos} rel_candidate={actual_rel} rel_A2={original_rel}"
                );
            }
        }
        println!("layer={layer} adapter_vs_A2_min_cos={min_cos:.9} max_diff={largest_diff:.6e}");
    }
}
