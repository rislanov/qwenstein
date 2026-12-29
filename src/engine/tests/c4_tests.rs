use super::{test_ops::*, *};
use crate::{
    embedding::{Rows, WIDTH, rms_scale, sigmoid},
    gguf::{GgmlType, Model},
    qsa::{
        HEAD_WIDTH, INDEX_HEADS, INDEX_WIDTH, KV_HEADS, Q8QsaState, QUERY_HEADS, QsaQuery,
        QsaScratch, TextRope,
    },
    quant::RowKernel,
    runtime::{
        plan::Role,
        trace::{Kind, Trace},
    },
};
use std::collections::BinaryHeap;
use std::{path::Path, ptr, sync::Arc, thread};

const QSA_STEP: i32 = 30;
const QSA_OBSERVE: i32 = 31;
const QSA_TIMING: i32 = 32;
const QSA_TOPK: i32 = 33;
const QSA_POOL_ONE: i32 = 34;
const QSA_POOL_INSPECT: i32 = 35;
const QSA_CAPTURE_MIXED: i32 = 36;
const QSA_PREFILL_SCALAR: i32 = 37;
const QSA_PREFILL_BATCH: i32 = 38;
const ATTENTION: usize = QUERY_HEADS * HEAD_WIDTH;
const ROWS: usize = 2051;
const CACHE_ROW: usize = 544;

#[repr(C)]
struct QsaMixedInput {
    tokens: *const generation::TokenInput,
    rows: i32,
}

#[repr(C)]
struct QsaSequence {
    mixed: *const f32,
    position: i32,
    rows: i32,
}

#[repr(C)]
struct SequenceObservation {
    output: *mut f32,
    rows: *mut u32,
    scores: *mut f32,
    attention: *mut f32,
    pool: *mut u16,
    tail: [[u16; INDEX_WIDTH]; 3],
}

struct QsaFixture {
    output: Vec<f32>,
    rows: Vec<u32>,
    scores: Vec<f32>,
    attention: Vec<f32>,
    pool: Vec<u16>,
    tail: [[u16; INDEX_WIDTH]; 3],
}

fn qsa_sequence(session: &Session<'_>, mode: i32, mixed: &[f32], parts: &[usize]) -> QsaFixture {
    let n: usize = parts.iter().sum();
    let baseline = mode == QSA_PREFILL_SCALAR;
    let mut capture = QsaFixture {
        output: vec![0.0; n * WIDTH],
        rows: vec![0; n * ROWS],
        scores: if baseline {
            vec![0.0; n * 1024]
        } else {
            Vec::new()
        },
        attention: if baseline {
            vec![0.0; n * ATTENTION]
        } else {
            Vec::new()
        },
        pool: vec![0; n / 4 * INDEX_WIDTH],
        tail: [[0; INDEX_WIDTH]; 3],
    };
    status(
        unsafe { ffi::qw_checkpoint(session.context.0.as_ptr(), 2, 0, 0) },
        "reset QSA fixture",
    )
    .unwrap();
    let mut base = 0;
    for &rows in parts {
        let input = QsaSequence {
            mixed: mixed[base * WIDTH..].as_ptr(),
            position: base as i32,
            rows: rows as i32,
        };
        let mut output = SequenceObservation {
            output: capture.output[base * WIDTH..].as_mut_ptr(),
            rows: capture.rows[base * ROWS..].as_mut_ptr(),
            scores: if baseline {
                capture.scores[base * 1024..].as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            attention: if baseline {
                capture.attention[base * ATTENTION..].as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            pool: capture.pool.as_mut_ptr(),
            tail: [[0; INDEX_WIDTH]; 3],
        };
        op(session, mode, 3, &input, &mut output);
        capture.tail = output.tail;
        base += rows;
    }
    capture
}

fn qsa_projection_reference(weights: &[u8], attention: &[f32]) -> Vec<f64> {
    let kernel = RowKernel::new(GgmlType::Q8_0, ATTENTION).unwrap();
    assert_eq!(weights.len(), WIDTH * kernel.row_bytes());
    assert_eq!(attention.len() % ATTENTION, 0);
    let mut decoded = vec![0.0f32; WIDTH * ATTENTION];
    for (row, packed) in decoded
        .chunks_exact_mut(ATTENTION)
        .zip(weights.chunks_exact(kernel.row_bytes()))
    {
        kernel.decode(packed, row).unwrap();
    }
    let n = attention.len() / ATTENTION;
    let mut reference = vec![0.0f64; n * WIDTH];
    let rows_per_worker = n.div_ceil(8);
    thread::scope(|scope| {
        for (result, input) in reference
            .chunks_mut(rows_per_worker * WIDTH)
            .zip(attention.chunks(rows_per_worker * ATTENTION))
        {
            let weights = &decoded;
            scope.spawn(move || {
                for (out, input) in result
                    .chunks_exact_mut(WIDTH)
                    .zip(input.chunks_exact(ATTENTION))
                {
                    for (value, row) in out.iter_mut().zip(weights.chunks_exact(ATTENTION)) {
                        *value = dot(row, input);
                    }
                }
            });
        }
    });
    reference
}

#[test]
#[ignore = "requires original GGUF shards, the frozen fixture, QWENSTEIN_ENGINE_QSA_BATCH=1 and exclusive Ada GPU"]
fn qsa_prefill_vs_decode() {
    let model = Arc::new(Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap());
    let weights = unsafe { model.map_weights().unwrap() };
    let mut session =
        Session::load_profile(Arc::clone(&model), &weights, 4096, false, None, false).unwrap();
    let fixture =
        crate::bench_fixture::Fixture::read(Path::new("tests/fixtures/fixture_4k.json")).unwrap();
    let tokens: Vec<_> = fixture
        .prompt_ids
        .iter()
        .enumerate()
        .map(|(p, &token)| {
            let previous = [1, 2].map(|back| p.checked_sub(back).map(|i| fixture.prompt_ids[i]));
            generation::token_input(&session.plan, p, token, previous).unwrap()
        })
        .collect();
    let n = tokens.len();
    assert_eq!(n, 3584);
    let mut mixed = vec![0.0f32; n * WIDTH];
    session
        .with_prefill_diagnostic_workers(|context| {
            let request = QsaMixedInput {
                tokens: tokens.as_ptr(),
                rows: n as i32,
            };
            // The synchronous diagnostic fills the complete mixed-row allocation.
            status(
                unsafe {
                    ffi::qw_op(
                        context,
                        QSA_CAPTURE_MIXED,
                        3,
                        (&raw const request).cast(),
                        mixed.as_mut_ptr().cast(),
                    )
                },
                "capture QSA fixture inputs",
            )
        })
        .unwrap();
    let mut failures = Vec::new();
    let weights = tensor(&session.plan, 3, Role::QsaOut);
    let baseline = qsa_sequence(&session, QSA_PREFILL_SCALAR, &mixed, &[n]);
    let reference = qsa_projection_reference(weights, &baseline.attention);
    for parts in [
        &[1][..],
        &[4],
        &[5],
        &[2050],
        &[2051],
        &[2052],
        &[3584],
        &[1001, 2583],
    ] {
        let count: usize = parts.iter().sum();
        let prefix =
            (count < n).then(|| qsa_sequence(&session, QSA_PREFILL_SCALAR, &mixed, &[count]));
        let scalar = prefix.as_ref().unwrap_or(&baseline);
        let batch = qsa_sequence(&session, QSA_PREFILL_BATCH, &mixed, parts);
        let pool_diff = batch
            .pool
            .iter()
            .zip(&scalar.pool)
            .filter(|(a, b)| a != b)
            .count();
        let tail_diff = batch
            .tail
            .as_flattened()
            .iter()
            .zip(scalar.tail.as_flattened())
            .filter(|(a, b)| a != b)
            .count();
        let mut min_cos = 1.0f64;
        let mut worst = 0;
        let mut near_ties = 0;
        let mut bad_selections = 0;
        let mut projection_ratio = 0.0f64;
        for p in 0..count {
            let expected = &scalar.output[p * WIDTH..(p + 1) * WIDTH];
            let actual = &batch.output[p * WIDTH..(p + 1) * WIDTH];
            let exact = &reference[p * WIDTH..(p + 1) * WIDTH];
            let norm = exact.iter().map(|x| x * x).sum::<f64>();
            assert!(
                norm.is_finite() && norm > 0.0,
                "invalid QSA FP64 norm at {parts:?}/{p}: {norm}"
            );
            let relative = |output: &[f32]| {
                let squared_error = output
                    .iter()
                    .zip(exact)
                    .map(|(&x, y)| (f64::from(x) - y).powi(2))
                    .sum::<f64>();
                (squared_error / norm).sqrt()
            };
            let row_ratio = relative(actual) / (1.5 * relative(expected) + 1e-6);
            let cosine =
                dot(actual, expected) / (dot(actual, actual) * dot(expected, expected)).sqrt();
            assert!(
                row_ratio.is_finite() && cosine.is_finite(),
                "invalid QSA projection at {parts:?}/{p}: ratio={row_ratio} cosine={cosine}"
            );
            projection_ratio = projection_ratio.max(row_ratio);
            if cosine < min_cos {
                min_cos = cosine;
                worst = p;
            }
            if p < ROWS {
                continue;
            }
            let selected = 2048 + (p + 1) % 4;
            let expected = &scalar.rows[p * ROWS..p * ROWS + selected];
            let actual = &batch.rows[p * ROWS..p * ROWS + selected];
            if actual == expected {
                continue;
            }
            let scores = &scalar.scores[p * 1024..p * 1024 + (p + 1) / 4];
            let mut sorted = scores.to_vec();
            sorted.sort_unstable_by(|a, b| b.total_cmp(a));
            let margin = 1e-4 * sorted[511].abs();
            let close = |row: &u32| (scores[*row as usize / 4] - sorted[511]).abs() < margin;
            let extra = actual
                .iter()
                .filter(|row| expected.binary_search(row).is_err());
            let omitted = expected
                .iter()
                .filter(|row| actual.binary_search(row).is_err());
            if sorted[511] - sorted[512] < margin && extra.chain(omitted).all(close) {
                near_ties += 1;
            } else {
                bad_selections += 1;
            }
        }
        println!(
            "E5 layer=3 parts={parts:?} pool_diff={pool_diff} tail_diff={tail_diff} near_ties={near_ties} bad_selection={bad_selections} min_cos={min_cos:.10} worst={worst} full_fp64_limit_ratio={projection_ratio:.7}"
        );
        if pool_diff != 0
            || tail_diff != 0
            || bad_selections != 0
            || min_cos < 0.9999
            || projection_ratio > 1.0
        {
            failures.push(parts.to_vec());
        }
    }
    assert!(
        failures.is_empty(),
        "QSA sequence criteria failed for {failures:?}"
    );
}

#[repr(C)]
struct QsaInput {
    position: u32,
    mixed: [f32; WIDTH],
}

#[repr(C)]
#[derive(Debug, PartialEq, Eq)]
struct PoolObservation {
    pool: [u16; INDEX_WIDTH],
    tail: [[u16; INDEX_WIDTH]; 3],
}

#[test]
#[ignore = "requires original GGUF shards, the fixture2100 trace and exclusive target GPU"]
fn qsa_pool_batch_one_spike() {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let inputs: Vec<_> = (0..4)
        .map(|position| QsaInput {
            position,
            mixed: floats(&trace, position, Some(3), Kind::MixerAttn)
                .try_into()
                .unwrap(),
        })
        .collect();
    let run = |mode| {
        status(
            unsafe { ffi::qw_checkpoint(session.context.0.as_ptr(), 2, 0, 0) },
            "reset QSA spike",
        )
        .unwrap();
        let mut output = [0.0f32; WIDTH];
        for input in &inputs[..3] {
            op(&session, QSA_STEP, 3, input, &mut output);
        }
        op(&session, mode, 3, &inputs[3], &mut output);
        let mut pool = PoolObservation {
            pool: [0; INDEX_WIDTH],
            tail: [[0; INDEX_WIDTH]; 3],
        };
        op(&session, QSA_POOL_INSPECT, 3, &inputs[3], &mut pool);
        (output, pool)
    };
    let (scalar, expected) = run(QSA_STEP);
    let (candidate, actual) = run(QSA_POOL_ONE);
    assert_eq!(actual, expected);
    assert!(
        candidate
            .iter()
            .zip(scalar)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let v1 = floats(&trace, 3, Some(3), Kind::AttnOut);
    let cosine = dot(&candidate, &v1) / (dot(&candidate, &candidate) * dot(&v1, &v1)).sqrt();
    println!("E5 pool layer=3 position=3 exact pool/tail/output vs C4, v1 cosine={cosine:.9}");
    assert!(cosine >= 0.9999);
}

#[repr(C)]
struct QsaObservation {
    output: [f32; WIDTH],
    attention: [f32; ATTENTION],
    key: [u8; CACHE_ROW],
    value: [u8; CACHE_ROW],
    rows: [u32; ROWS],
    count: u32,
    contiguous: u32,
    scores: [f32; 1024],
}

impl Default for QsaObservation {
    fn default() -> Self {
        Self {
            output: [0.0; WIDTH],
            attention: [0.0; ATTENTION],
            key: [0; CACHE_ROW],
            value: [0; CACHE_ROW],
            rows: [0; ROWS],
            count: 0,
            contiguous: 0,
            scores: [0.0; 1024],
        }
    }
}

fn rotate(row: &mut [f32], norm: &[f32], rope: &TextRope) {
    let scale = rms_scale(row);
    for (value, &weight) in row.iter_mut().zip(norm) {
        *value = (*value * scale) * weight;
    }
    rope.rotate(row).unwrap();
}

struct Oracle<'a> {
    query_gate: Rows<'a>,
    key: Rows<'a>,
    value: Rows<'a>,
    index_q: Rows<'a>,
    index_k: Rows<'a>,
    output: &'a [u8],
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    iq_norm: Vec<f32>,
    ik_norm: Vec<f32>,
    cache: Q8QsaState,
    select: QsaScratch,
    words: [u32; WIDTH / 2],
}

impl<'a> Oracle<'a> {
    fn load(weights: &'a MappedWeights<'_>, plan: &'a Plan<'_>, layer: i32) -> Self {
        let load =
            |name, n| Rows::load(weights, &format!("blk.{layer}.{name}.weight"), WIDTH, n).unwrap();
        let norm = |role| {
            tensor(plan, layer, role)
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        Self {
            query_gate: load("attn_q", 2 * ATTENTION),
            key: load("attn_k", KV_HEADS * HEAD_WIDTH),
            value: load("attn_v", KV_HEADS * HEAD_WIDTH),
            index_q: load("indexer.q_proj", INDEX_HEADS * INDEX_WIDTH),
            index_k: load("indexer.k_proj", INDEX_WIDTH),
            output: tensor(plan, layer, Role::QsaOut),
            query_norm: norm(Role::QsaQNorm),
            key_norm: norm(Role::QsaKNorm),
            iq_norm: norm(Role::IndexQNorm),
            ik_norm: norm(Role::IndexKNorm),
            cache: Q8QsaState::new(4096).unwrap(),
            select: QsaScratch::default(),
            words: [0; WIDTH / 2],
        }
    }

    fn push(
        &mut self,
        input: &QsaInput,
    ) -> ([[f32; HEAD_WIDTH]; KV_HEADS], [[f32; HEAD_WIDTH]; KV_HEADS]) {
        let rope = TextRope::at(input.position as usize);
        let mut key = [[0.0; HEAD_WIDTH]; KV_HEADS];
        let mut value = [[0.0; HEAD_WIDTH]; KV_HEADS];
        let mut index = [0.0; INDEX_WIDTH];
        self.key
            .project(&input.mixed, key.as_flattened_mut(), &mut self.words)
            .unwrap();
        self.value
            .project(&input.mixed, value.as_flattened_mut(), &mut self.words)
            .unwrap();
        self.index_k
            .project(&input.mixed, &mut index, &mut self.words)
            .unwrap();
        for row in &mut key {
            rotate(row, &self.key_norm, &rope);
        }
        self.cache
            .push(&key, &value, index, |first, pool| {
                rotate(pool, &self.ik_norm, &TextRope::at(first))
            })
            .unwrap();
        (key, value)
    }

    fn attend(&mut self, input: &QsaInput) -> [f32; ATTENTION] {
        let mut qg = [0.0; 2 * ATTENTION];
        let mut query = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
        let mut index = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
        self.query_gate
            .project(&input.mixed, &mut qg, &mut self.words)
            .unwrap();
        self.index_q
            .project(&input.mixed, index.as_flattened_mut(), &mut self.words)
            .unwrap();
        let rope = TextRope::at(input.position as usize);
        for (dst, source) in query.iter_mut().zip(qg.chunks_exact(2 * HEAD_WIDTH)) {
            dst.copy_from_slice(&source[..HEAD_WIDTH]);
            rotate(dst, &self.query_norm, &rope);
        }
        for row in &mut index {
            rotate(row, &self.iq_norm, &rope);
        }
        let mut attention = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
        self.cache
            .attend_pinned(
                QsaQuery {
                    position: input.position as usize,
                    index: &index,
                    heads: &query,
                    scale: 0.0625,
                },
                &mut self.select,
                &mut attention,
            )
            .unwrap();
        for (row, qg) in attention.iter_mut().zip(qg.chunks_exact(2 * HEAD_WIDTH)) {
            for (out, &gate) in row.iter_mut().zip(&qg[HEAD_WIDTH..]) {
                *out *= sigmoid(gate);
            }
        }
        attention.as_flattened().try_into().unwrap()
    }
}

fn run_qsa(layers: &[i32], last: u32) {
    let model = Model::open(env_path("QWEN_SHARD1"), env_path("QWEN_SHARD2")).unwrap();
    let weights = unsafe { model.map_weights().unwrap() };
    let session = Session::load_reference_layers(&weights, 4096).unwrap();
    let trace = Trace::open(&env_path("QWEN_TRACE_DIR")).unwrap();
    let mut out = Box::new(QsaObservation::default());
    let mut scratch = [0.0f32; WIDTH];
    let mut failures = Vec::new();
    for &layer in layers {
        let id = Some(layer as u32);
        let mut oracle = Oracle::load(&weights, &session.plan, layer);
        let mut mismatches = 0;
        let mut early_kv = None;
        for position in 0..=last {
            let input = QsaInput {
                position,
                mixed: floats(&trace, position, id, Kind::MixerAttn)
                    .try_into()
                    .unwrap(),
            };
            let sample = matches!(position, 0 | 1 | 100 | 2050 | 2051 | 2075 | 2099);
            let (k, v) = oracle.push(&input);
            if sample || position >= 2051 {
                op(&session, QSA_OBSERVE, layer, &input, out.as_mut());
                let want = trace.u32s(position, id, Kind::Visibility).unwrap();
                let actual: Vec<_> = if out.contiguous != 0 {
                    (0..out.count).collect()
                } else {
                    out.rows[..out.count as usize].to_vec()
                };
                assert!(actual.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!(actual.len(), want.len());
                if actual != want {
                    mismatches += 1;
                    let group_count = (position as usize + 1) / 4;
                    let score = |row: u32| out.scores[row as usize / 4];
                    let extra: Vec<_> = actual
                        .iter()
                        .copied()
                        .filter(|r| want.binary_search(r).is_err())
                        .collect();
                    let omitted: Vec<_> = want
                        .iter()
                        .copied()
                        .filter(|r| actual.binary_search(r).is_err())
                        .collect();
                    let mut ranked = out.scores[..group_count].to_vec();
                    ranked.sort_unstable_by(|a, b| b.total_cmp(a));
                    let gap = ranked[511] - ranked[512];
                    let margin = 1e-4 * ranked[511].abs();
                    let all_close = extra
                        .iter()
                        .chain(&omitted)
                        .all(|&r| (score(r) - ranked[511]).abs() < margin);
                    println!(
                        "layer={layer} pos={position} swapped_rows={} score_gap={gap:.6e} margin={margin:.6e}",
                        extra.len()
                    );
                    if !(gap < margin && all_close) {
                        failures.push((layer, position, "selected rows"));
                    }
                }
                if sample {
                    let hidden = oracle.attend(&input);
                    let reference = gemv64(GgmlType::Q8_0, oracle.output, &hidden);
                    let v1 = floats(&trace, position, id, Kind::AttnOut);
                    let old = diff(&v1, &reference).0;
                    let new = diff(&out.output, &reference).0;
                    let cos = dot(&v1, &out.output)
                        / (dot(&v1, &v1) * dot(&out.output, &out.output)).sqrt();
                    let kv = decode_kv(&out.key);
                    let vv = decode_kv(&out.value);
                    let kv_error = [diff(&kv, k.as_flattened()).0, diff(&vv, v.as_flattened()).0];
                    if position == 1 {
                        early_kv = Some(kv_error);
                    }
                    if position == 2099 {
                        let early = early_kv.unwrap();
                        let [key, value] = std::array::from_fn(|i| kv_error[i] / early[i]);
                        println!(
                            "layer={layer} kv_row_quantization_late_to_early={key:.6}/{value:.6}"
                        );
                        if key > 2.0 || value > 2.0 {
                            failures.push((layer, position, "KV row quantization error"));
                        }
                    }
                    println!(
                        "layer={layer} pos={position} cos={cos:.9} ref64_reference={old:.6e} ref64_candidate={new:.6e} hidden_rel={:.6e} key_rel={:.6e} value_rel={:.6e}",
                        diff(&out.attention, &hidden).0,
                        kv_error[0],
                        kv_error[1]
                    );
                    if !(cos >= 0.9999 && new <= 1.5 * old + 1e-6) {
                        failures.push((layer, position, "projection"));
                    }
                }
            } else {
                op(&session, QSA_STEP, layer, &input, &mut scratch);
            }
            if position == 2099 {
                let mut us = 0.0f32;
                op(&session, QSA_TIMING, layer, &input, &mut us);
                println!(
                    "layer={layer} qsa_and_post_us={us:.3} visibility_mismatches={mismatches}/49"
                );
                if !(us > 0.0 && us <= 90.0) {
                    failures.push((layer, position, "layer timing"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "C4 failures: {failures:?}");
}

fn decode_kv(bytes: &[u8; CACHE_ROW]) -> [f32; KV_HEADS * HEAD_WIDTH] {
    let row = RowKernel::new(GgmlType::Q8_0, HEAD_WIDTH).unwrap();
    let mut decoded = [[0.0; HEAD_WIDTH]; KV_HEADS];
    for (packed, head) in bytes.chunks_exact(CACHE_ROW / KV_HEADS).zip(&mut decoded) {
        row.decode(packed, head).unwrap();
    }
    decoded.as_flattened().try_into().unwrap()
}

#[test]
#[ignore = "requires original GGUF shards, fixture2100 and exclusive RTX Ada device"]
fn op_qsa_spike() {
    run_qsa(&[3], 0);
}

#[test]
#[ignore = "requires original GGUF shards, fixture2100 and exclusive RTX Ada device"]
fn op_qsa_sequence() {
    run_qsa(&[3, 39], 2099);
}

#[test]
#[ignore = "requires exclusive RTX Ada device"]
fn topk_matches_heap() {
    let ctx = Context::open(4096).unwrap();
    let mut comparisons = 0;
    for n in [513, 1000, 4096, 32768] {
        let mut seed = 0x83f6_d10au32;
        for case in 0..6 {
            let scores: Vec<_> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match case {
                        0 => 0.0,
                        1 => f32::from_bits(seed & 0x8000_0000),
                        2 => (seed % 7) as f32 - 3.0,
                        _ => (seed as i32 as f32) / i32::MAX as f32,
                    }
                })
                .collect();
            let mut heap: BinaryHeap<u64> = scores
                .iter()
                .enumerate()
                .map(|(id, &score)| {
                    let bits = score.to_bits();
                    let order = if score.is_sign_negative() {
                        !bits
                    } else {
                        bits ^ (1 << 31)
                    };
                    (u64::from(order) << 32) | u64::from(!(id as u32))
                })
                .collect();
            let mut expected: [u32; 512] = std::array::from_fn(|_| !(heap.pop().unwrap() as u32));
            expected.sort_unstable();
            let mut actual = [u32::MAX; 512];
            status(
                unsafe {
                    ffi::qw_op(
                        ctx.0.as_ptr(),
                        QSA_TOPK,
                        n,
                        scores.as_ptr().cast(),
                        actual.as_mut_ptr().cast(),
                    )
                },
                "run radix top-k",
            )
            .unwrap();
            assert_eq!(actual, expected, "n={n} pattern={case}");
            comparisons += actual.len();
        }
    }
    println!(
        "qwenstein test evidence {}",
        serde_json::json!({"rows": comparisons})
    );
}

// One synthetic layer at the last four positions of a 512K window. Integer
// index dots force exact ties, including ties across the 512th group.
#[test]
#[ignore = "requires an exclusive supported CUDA GPU, no model"]
fn qsa_512k_groups() {
    const GROUPS: usize = 131_072;
    const COLS: usize = 4;
    let scale = (INDEX_WIDTH as f64).sqrt().recip() as f32;
    let mut scores = vec![f32::NAN; COLS * GROUPS];
    let mut rows = vec![[-1i32; ROWS + 2]; COLS];
    let mut output = vec![f32::NAN; COLS * ATTENTION];

    for batch in [false, true] {
        // The diagnostic copies four score rows, four (IDs, count, contiguous)
        // records and four attention vectors back before returning.
        let status = unsafe {
            ffi::qw_test_qsa_512k(
                i32::from(batch),
                scores.as_mut_ptr(),
                rows.as_mut_ptr().cast(),
                output.as_mut_ptr(),
            )
        };
        assert_eq!(status, 0, "QSA 512K batch={batch}");
        let mut max_error = 0.0_f64;
        for col in 0..COLS {
            let end = 524_288 - 3 + col;
            let groups = end / 4;
            let rank = |g: usize| {
                if col == 0 {
                    0
                } else {
                    match g {
                        0 => 512,
                        65_535 => 513,
                        65_536 => 514,
                        131_071 => 515,
                        _ => g % 251 + 1,
                    }
                }
            };
            if col == COLS - 1 {
                assert!((65_536..groups).all(|g| rank(g) != rank(g - 65_536)));
            }
            for g in 0..groups {
                let expected = rank(g) as f32 * scale;
                assert_eq!(
                    scores[col * GROUPS + g],
                    expected,
                    "batch={batch} col={col} group={g}"
                );
            }
            if groups < GROUPS {
                assert!(
                    scores[col * GROUPS + groups].is_nan(),
                    "scored an incomplete group"
                );
            }
            let mut order: Vec<_> = (0..groups).collect();
            order.sort_unstable_by_key(|&g| (std::cmp::Reverse(rank(g)), g));
            order.truncate(512);
            order.sort_unstable();
            let selected: Vec<_> = order
                .into_iter()
                .flat_map(|g| 4 * g..4 * g + 4)
                .chain(groups * 4..end)
                .collect();
            assert_eq!(rows[col][ROWS], selected.len() as i32);
            assert_eq!(rows[col][ROWS + 1], 0);
            for (i, &row) in selected.iter().enumerate() {
                assert_eq!(rows[col][i], row as i32, "batch={batch} col={col} slot={i}");
            }

            // Independent FP64 softmax and gated weighted sum on the reference
            // rows. The query has one nonzero coordinate (+/-16), scaled by 1/16.
            for head in 0..QUERY_HEADS {
                let kv = head / 8;
                let sign = if head % 2 == 0 { 1.0 } else { -1.0 };
                let gate = (head % 3) as f64 - 1.0;
                let mut sum = [0.0_f64; HEAD_WIDTH];
                let mut mass = 0.0;
                for &row in &selected {
                    let key = (((row ^ (row >> 16)) + kv) % 5) as f64 - 2.0;
                    let weight = (sign * key).exp();
                    mass += weight;
                    for (lane, value) in sum.iter_mut().enumerate() {
                        let channel = kv * HEAD_WIDTH + lane;
                        let code =
                            (13 * row + 7 * (row >> 8) + 11 * (row >> 16) + 3 * channel) % 127;
                        *value += weight * (code as f64 - 63.0) / 64.0;
                    }
                }
                for (lane, value) in sum.iter().enumerate() {
                    let expected = value / mass / (1.0 + (-gate).exp());
                    let actual = output[col * ATTENTION + head * HEAD_WIDTH + lane] as f64;
                    let error = (actual - expected).abs();
                    assert!(
                        error <= 1e-6,
                        "batch={batch} col={col} head={head} lane={lane}: {actual} vs {expected}, abs_error={error}"
                    );
                    max_error = max_error.max(error);
                }
            }
        }
        println!(
            "qwenstein test evidence {}",
            serde_json::json!({
                "batch":batch, "groups":GROUPS, "positions":COLS,
                "rows":rows.iter().map(|r| r[ROWS]).collect::<Vec<_>>(),
                "max_abs_error": max_error
            })
        );
    }
}
