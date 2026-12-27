//! Pinned Qwen4 trunk tensor roles and borrowed GGUF payloads.

use crate::gguf::{GgmlType, MappedWeights};
use std::{ffi::c_void, io};

pub(super) const BLOCKS: usize = 40;
pub(super) const EXPERTS: usize = 256;
pub(super) const TRUNK_TENSORS: usize = 760;

#[derive(Clone, Copy)]
#[repr(i32)]
pub(super) enum Role {
    AttnNorm,
    AttnDown,
    AttnUp,
    FfnNorm,
    FfnDown,
    FfnUp,
    Router,
    SharedRouter,
    SharedGate,
    SharedUp,
    SharedDown,
    GdnQkvGate,
    GdnBetaAlpha,
    GdnConv,
    GdnDt,
    GdnA,
    GdnNorm,
    GdnOut,
    QsaQ,
    QsaK,
    QsaV,
    QsaOut,
    QsaQNorm,
    QsaKNorm,
    IndexQ,
    IndexK,
    IndexQNorm,
    IndexKNorm,
    PleKey,
    PleValue,
    PleConv,
    PleKeyNorm,
    PleQueryNorm,
    PleConvNorm,
    HeadNorm,
    HeadDown,
    HeadUp,
    Head,
}

#[repr(C)]
pub(super) struct Tensor {
    pub role: Role,
    pub layer: i32,
    pub kind: i32,
    pub padding: i32,
    pub ne: [i64; 4],
    pub host: *const c_void,
    pub bytes: u64,
}

type Spec = (Role, &'static str, GgmlType, &'static [u64]);
use GgmlType::{Bf16, F16, F32, Iq4Nl, Iq4Xs, Q4K, Q5K, Q6K, Q8_0};
use Role::*;

const EVERY_BLOCK: [Spec; 11] = [
    (AttnNorm, "hc_attn_norm.weight", F32, &[8192]),
    (AttnDown, "hc_attn_down_inject.weight", Q8_0, &[8192, 260]),
    (AttnUp, "hc_attn_up.weight", Q8_0, &[256, 8192]),
    (FfnNorm, "hc_ffn_norm.weight", F32, &[8192]),
    (FfnDown, "hc_ffn_down_inject.weight", Q8_0, &[8192, 260]),
    (FfnUp, "hc_ffn_up.weight", Q8_0, &[256, 8192]),
    (Router, "ffn_gate_inp.weight", F32, &[2048, 256]),
    (SharedRouter, "ffn_gate_inp_shexp.weight", F32, &[2048]),
    (SharedGate, "ffn_gate_shexp.weight", Q8_0, &[2048, 512]),
    (SharedUp, "ffn_up_shexp.weight", Q8_0, &[2048, 512]),
    (SharedDown, "ffn_down_shexp.weight", Q8_0, &[512, 2048]),
];

const GDN: [Spec; 7] = [
    (GdnQkvGate, "attn_qkv_gate.weight", Q8_0, &[2048, 12288]),
    (GdnBetaAlpha, "ssm_beta_alpha.weight", Q8_0, &[2048, 64]),
    (GdnConv, "ssm_conv1d.weight", F32, &[4, 8192]),
    (GdnDt, "ssm_dt.bias", F32, &[32]),
    (GdnA, "ssm_a", F32, &[32]),
    (GdnNorm, "ssm_norm.weight", F32, &[128]),
    (GdnOut, "ssm_out.weight", Q8_0, &[4096, 2048]),
];

const QSA: [Spec; 10] = [
    (QsaQ, "attn_q.weight", Q8_0, &[2048, 8192]),
    (QsaK, "attn_k.weight", Q8_0, &[2048, 512]),
    (QsaV, "attn_v.weight", Q8_0, &[2048, 512]),
    (QsaOut, "attn_output.weight", Q8_0, &[4096, 2048]),
    (QsaQNorm, "attn_q_norm.weight", F32, &[256]),
    (QsaKNorm, "attn_k_norm.weight", F32, &[256]),
    (IndexQ, "indexer.q_proj.weight", Bf16, &[2048, 512]),
    (IndexK, "indexer.k_proj.weight", Bf16, &[2048, 128]),
    (IndexQNorm, "indexer.q_norm.weight", F32, &[128]),
    (IndexKNorm, "indexer.k_norm.weight", F32, &[128]),
];

const PLE: [Spec; 6] = [
    (PleKey, "ple_key.weight", Bf16, &[2048, 8192]),
    (PleValue, "ple_value.weight", Bf16, &[2048, 2048]),
    (PleConv, "ple_conv1d.weight", F16, &[4, 8192]),
    (PleKeyNorm, "ple_norm_key.weight", F32, &[8192]),
    (PleQueryNorm, "ple_norm_query.weight", F32, &[8192]),
    (PleConvNorm, "ple_norm_conv.weight", F32, &[8192]),
];

const GLOBAL: [Spec; 4] = [
    (HeadNorm, "output_hc_norm.weight", F32, &[8192]),
    (HeadDown, "output_hc_down.weight", Q8_0, &[8192, 256]),
    (HeadUp, "output_hc_up.weight", Q8_0, &[256, 8192]),
    (Head, "output.weight", Q8_0, &[2048, 248320]),
];

pub(super) struct Plan<'a> {
    pub dense: Vec<Tensor>,
    pub embedding: &'a [u8],
    pub ple_embedding: &'a [u8],
    pub experts: [[&'a [u8]; 3]; BLOCKS],
}

impl<'a> Plan<'a> {
    pub fn read(weights: &'a MappedWeights<'_>) -> io::Result<Self> {
        let mut dense = Vec::with_capacity(TRUNK_TENSORS);
        let mut experts = [[&[][..]; 3]; BLOCKS];
        let mut add = |layer: Option<usize>, (role, suffix, kind, dims): Spec| -> io::Result<()> {
            let name = layer.map_or_else(|| suffix.to_owned(), |l| format!("blk.{l}.{suffix}"));
            let payload = payload(weights, &name, kind, dims)?;
            let mut ne = [1; 4];
            for (dim, &size) in ne.iter_mut().zip(dims) {
                *dim = size as i64;
            }
            dense.push(Tensor {
                role,
                layer: layer.map_or(-1, |n| n as i32),
                kind: kind as i32,
                padding: 0,
                ne,
                host: payload.as_ptr().cast(),
                bytes: payload.len() as u64,
            });
            Ok(())
        };
        for spec in GLOBAL {
            add(None, spec)?;
        }
        for (layer, experts) in experts.iter_mut().enumerate() {
            let attention = if layer % 4 == 3 {
                QSA.as_slice()
            } else {
                GDN.as_slice()
            };
            for &spec in EVERY_BLOCK.iter().chain(attention) {
                add(Some(layer), spec)?;
            }
            if layer == 1 {
                for spec in PLE {
                    add(Some(layer), spec)?;
                }
            }
            let (up, down) = match layer {
                0..=7 => (Iq4Xs, Q5K),
                8..=31 => (Q4K, Q5K),
                _ => (Q5K, Q6K),
            };
            let expert = |plane, kind, dims: &[u64]| {
                payload(
                    weights,
                    &format!("blk.{layer}.ffn_{plane}_exps.weight"),
                    kind,
                    dims,
                )
            };
            *experts = [
                expert("gate", up, &[2048, 512, 256])?,
                expert("up", up, &[2048, 512, 256])?,
                expert("down", down, &[512, 2048, 256])?,
            ];
        }
        let embedding = payload(weights, "token_embd.weight", Q5K, &[2048, 248320])?;
        let ple_embedding = payload(
            weights,
            "per_layer_token_embd.weight",
            Iq4Nl,
            &[128, 160003584],
        )?;
        debug_assert_eq!(dense.len(), TRUNK_TENSORS);
        Ok(Self {
            dense,
            embedding,
            ple_embedding,
            experts,
        })
    }

    #[cfg(test)]
    pub fn reference_slot(&self, layer: usize, expert: usize) -> (i32, [&'a [u8]; 3]) {
        let first_layer = if layer < 8 { 0 } else { 8 };
        let slot = ((layer - first_layer) * EXPERTS + expert) as i32;
        (slot, expert_planes(self.experts[layer], expert))
    }
}

pub(super) fn expert_planes(planes: [&[u8]; 3], expert: usize) -> [&[u8]; 3] {
    planes.map(|plane| {
        let width = plane.len() / EXPERTS;
        &plane[expert * width..(expert + 1) * width]
    })
}

pub(super) fn payload<'a>(
    weights: &'a MappedWeights<'_>,
    name: &str,
    kind: GgmlType,
    dims: &[u64],
) -> io::Result<&'a [u8]> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected {kind:?} {dims:?}"),
        )
    };
    let (tensor, bytes) = weights.get(name).ok_or_else(invalid)?;
    let (block, size) = kind.block_layout();
    let len = dims.iter().product::<u64>() / block * size;
    if tensor.kind != kind || tensor.dimensions != dims || bytes.len() as u64 != len {
        return Err(invalid());
    }
    Ok(bytes)
}
