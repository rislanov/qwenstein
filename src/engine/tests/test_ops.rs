use super::*;
use crate::{
    gguf::GgmlType,
    quant::RowKernel,
    runtime::{
        plan::{Role, Tensor},
        trace::{Kind, Trace},
    },
};
use std::{env, path::PathBuf};

pub(super) fn env_path(key: &str) -> PathBuf {
    env::var_os(key)
        .unwrap_or_else(|| panic!("set {key}"))
        .into()
}

pub(super) fn op<I, O>(session: &Session<'_>, kind: i32, site: i32, input: &I, output: &mut O) {
    // Each caller uses the exact initialized host buffers for its selected debug op.
    status(
        unsafe {
            ffi::qw_op(
                session.context.0.as_ptr(),
                kind,
                site,
                (input as *const I).cast(),
                (output as *mut O).cast(),
            )
        },
        "run diagnostic op",
    )
    .unwrap();
}

pub(super) fn floats(trace: &Trace, pos: u32, layer: Option<u32>, kind: Kind) -> Vec<f32> {
    trace
        .floats(pos, layer, kind)
        .unwrap_or_else(|err| panic!("{pos}/{layer:?}/{kind:?}: {err}"))
}

pub(super) fn tensor<'a>(plan: &'a Plan<'_>, layer: i32, role: Role) -> &'a [u8] {
    let Tensor { host, bytes, .. } = *plan
        .dense
        .iter()
        .find(|t| t.layer == layer && t.role as i32 == role as i32)
        .unwrap();
    // The plan borrows the immutable model map for every validated tensor.
    unsafe { std::slice::from_raw_parts(host.cast(), bytes as usize) }
}

pub(super) fn gemv64(kind: GgmlType, weights: &[u8], input: &[f32]) -> Vec<f32> {
    let kernel = RowKernel::new(kind, input.len()).unwrap();
    assert_eq!(weights.len() % kernel.row_bytes(), 0);
    let mut row = vec![0.0f32; input.len()];
    weights
        .chunks_exact(kernel.row_bytes())
        .map(|bytes| {
            kernel.decode(bytes, &mut row).unwrap();
            dot(&row, input) as f32
        })
        .collect()
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

pub(super) fn diff(actual: &[f32], expected: &[f32]) -> (f64, f32) {
    assert_eq!(actual.len(), expected.len());
    let error2: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    let max = actual
        .iter()
        .zip(expected)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    ((error2 / dot(expected, expected)).sqrt(), max)
}

pub(super) fn nonlinearity_passes(actual: &[f32], expected: &[f32]) -> bool {
    let (rel, max) = diff(actual, expected);
    let peak = expected.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    rel <= 1e-4 && max <= 1e-3 * peak
}
