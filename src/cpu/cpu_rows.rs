//! Four routed rows per Q8_K activation load. GGML block formats and the
//! IQ4 table follow the pinned ggml-common.h and AVX2 row oracle.

use crate::gguf::GgmlType;
use std::arch::x86_64::*;

#[derive(Clone, Copy, Eq, PartialEq)]
#[repr(u32)]
pub(super) enum RowMode {
    Control,
    Avx2,
    Vnni,
}

impl RowMode {
    pub fn from_bits(value: u32) -> Self {
        match value {
            1 => Self::Avx2,
            2 => Self::Vnni,
            _ => Self::Control,
        }
    }

    pub fn supported(self) -> bool {
        self == Self::Control
            || (is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("f16c")
                && (self != Self::Vnni || is_x86_feature_detected!("avxvnni")))
    }
}

pub(super) type Rows4 = unsafe fn(GgmlType, [&[u8]; 4], &[u8]) -> [f32; 4];

pub(super) fn select(mode: RowMode) -> Option<Rows4> {
    match mode {
        RowMode::Control => None,
        RowMode::Avx2 => Some(avx2),
        RowMode::Vnni => Some(vnni),
    }
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn avx2(kind: GgmlType, rows: [&[u8]; 4], x: &[u8]) -> [f32; 4] {
    unsafe { execute::<false>(kind, rows, x) }
}

#[target_feature(enable = "avx2,f16c,avxvnni")]
unsafe fn vnni(kind: GgmlType, rows: [&[u8]; 4], x: &[u8]) -> [f32; 4] {
    unsafe { execute::<true>(kind, rows, x) }
}

#[inline(always)]
unsafe fn load(bytes: &[u8], offset: usize) -> __m256i {
    let block = &bytes[offset..offset + 32];
    unsafe { _mm256_loadu_si256(block.as_ptr().cast()) }
}

fn word(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline(always)]
unsafe fn half(bits: u16) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)))) }
}

#[inline(always)]
unsafe fn sum4(x: __m128i) -> i32 {
    unsafe {
        let p = _mm_hadd_epi32(x, x);
        _mm_cvtsi128_si32(_mm_hadd_epi32(p, p))
    }
}

#[inline(always)]
unsafe fn dot_groups<const VNNI: bool>(q: __m256i, x: __m256i) -> [i32; 2] {
    unsafe {
        let block = if VNNI {
            _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), q, x)
        } else {
            _mm256_madd_epi16(_mm256_maddubs_epi16(q, x), _mm256_set1_epi16(1))
        };
        [
            sum4(_mm256_castsi256_si128(block)),
            sum4(_mm256_extracti128_si256::<1>(block)),
        ]
    }
}

#[inline(always)]
unsafe fn nibble(raw: __m256i, high: bool) -> __m256i {
    unsafe {
        let value = if high {
            _mm256_srli_epi16::<4>(raw)
        } else {
            raw
        };
        _mm256_and_si256(value, _mm256_set1_epi8(15))
    }
}

fn scales(row: &[u8], group: usize) -> (i32, i32) {
    let s = &row[4..16];
    if group < 4 {
        (i32::from(s[group] & 63), i32::from(s[group + 4] & 63))
    } else {
        let d = (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
        let m = (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
        (i32::from(d), i32::from(m))
    }
}

#[inline(always)]
unsafe fn linear<const VNNI: bool>(
    row: &[u8],
    q: &[__m256i; 8],
    sums: &[i32; 16],
    high_bit: bool,
) -> f32 {
    unsafe {
        let mut main = 0;
        let mut bias = 0;
        for (group, &x) in q.iter().enumerate() {
            let (d, m) = scales(row, group);
            let packed = load(row, if high_bit { 48 } else { 16 } + 32 * (group / 2));
            let mut w = nibble(packed, group % 2 != 0);
            if high_bit {
                let bit = _mm256_set1_epi8((1u8 << group) as i8);
                let zero =
                    _mm256_cmpeq_epi8(_mm256_and_si256(load(row, 16), bit), _mm256_setzero_si256());
                w = _mm256_or_si256(w, _mm256_andnot_si256(zero, _mm256_set1_epi8(16)));
            }
            let [a, b] = dot_groups::<VNNI>(w, x);
            main += d * (a + b);
            bias += m * (sums[2 * group] + sums[2 * group + 1]);
        }
        half(word(row, 0)) * main as f32 - half(word(row, 2)) * bias as f32
    }
}

#[inline(always)]
unsafe fn q6(row: &[u8], q: &[__m256i; 8], sums: &[i32; 16]) -> f32 {
    unsafe {
        let mut main = 0;
        for (group, &x) in q.iter().enumerate() {
            let pos = group % 4;
            let lo = nibble(load(row, 64 * (group / 4) + 32 * (pos % 2)), pos >= 2);
            let raw = load(row, 128 + 32 * (group / 4));
            let shift = _mm_cvtsi32_si128((2 * pos) as i32);
            let hi = _mm256_and_si256(_mm256_srl_epi16(raw, shift), _mm256_set1_epi8(3));
            let w = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(hi));
            let [a, b] = dot_groups::<false>(w, x);
            for (i, product) in [a, b].into_iter().enumerate() {
                let index = 2 * group + i;
                main += i32::from(row[192 + index] as i8) * (product - 32 * sums[index]);
            }
        }
        half(word(row, 208)) * main as f32
    }
}

#[inline(always)]
unsafe fn iq4(row: &[u8], q: &[__m256i; 8]) -> f32 {
    unsafe {
        const CODES: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(CODES.as_ptr().cast()));
        let mut main = 0;
        for (group, &x) in q.iter().enumerate() {
            let scale = ((row[4 + group / 2] >> (4 * (group % 2))) & 15) as i32
                + (i32::from((word(row, 2) >> (2 * group)) & 3) << 4)
                - 32;
            let packed = _mm_loadu_si128(row[8 + group * 16..][..16].as_ptr().cast());
            let mask = _mm_set1_epi8(15);
            let low = _mm_and_si128(packed, mask);
            let high = _mm_and_si128(_mm_srli_epi16::<4>(packed), mask);
            let w = _mm256_shuffle_epi8(lut, _mm256_set_m128i(high, low));
            let [a, b] = dot_groups::<false>(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
            main += scale * (a + b);
        }
        half(word(row, 0)) * main as f32
    }
}

#[inline(always)]
unsafe fn execute<const VNNI: bool>(kind: GgmlType, rows: [&[u8]; 4], input: &[u8]) -> [f32; 4] {
    let stride = match kind {
        GgmlType::Q4K => 144,
        GgmlType::Q5K => 176,
        GgmlType::Q6K => 210,
        GgmlType::Iq4Xs => 136,
        _ => unreachable!("routed weight type"),
    };
    let mut sums = [0.0; 4];
    for (block, x) in input.chunks_exact(292).enumerate() {
        let scale = f32::from_le_bytes(x[..4].try_into().unwrap());
        let q = std::array::from_fn(|group| unsafe { load(x, 4 + group * 32) });
        let q8_sums = std::array::from_fn(|group| i32::from(word(x, 260 + group * 2) as i16));
        for (sum, row) in sums.iter_mut().zip(rows) {
            let row = &row[block * stride..][..stride];
            let contribution = unsafe {
                match kind {
                    GgmlType::Q4K => linear::<VNNI>(row, &q, &q8_sums, false),
                    GgmlType::Q5K => linear::<VNNI>(row, &q, &q8_sums, true),
                    GgmlType::Q6K => q6(row, &q, &q8_sums),
                    GgmlType::Iq4Xs => iq4(row, &q),
                    _ => unreachable!("routed weight type"),
                }
            };
            *sum += scale * contribution;
        }
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::Model, quant::RowKernel};

    #[test]
    #[ignore = "requires the pinned GGUF shards"]
    fn cpu_four_rows_match_ggml() {
        let shard = |name| std::env::var_os(name).unwrap_or_else(|| panic!("set {name}"));
        let model = Model::open(shard("QWEN_SHARD1"), shard("QWEN_SHARD2")).unwrap();
        let weights = unsafe { model.map_weights().unwrap() };
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.20.ffn_gate_exps.weight",
            "blk.32.ffn_gate_exps.weight",
            "blk.35.ffn_down_exps.weight",
        ] {
            let (tensor, weights) = weights.get(name).unwrap();
            let k = tensor.dimensions[0] as usize;
            let kernel = RowKernel::new(tensor.kind, k).unwrap();
            let stride = kernel.row_bytes();
            let input: Vec<_> = (0..k)
                .map(|i| ((i * 97 % 443) as f32 - 221.0) / 222.0)
                .collect();
            let mut scratch = vec![0; kernel.activation_words()];
            let activation = kernel.encode(&input, &mut scratch).unwrap();
            let mut expected = Vec::new();
            let mut exact = Vec::new();
            let mut row_values = vec![0.0; k];
            let rows: Vec<_> = weights.chunks_exact(stride).take(512).collect();
            for &row in &rows {
                expected.push(kernel.dot(row, &activation).unwrap());
                kernel.decode(row, &mut row_values).unwrap();
                exact.push(
                    row_values
                        .iter()
                        .zip(&input)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>(),
                );
            }
            let squared_error = |values: &[f32]| {
                values
                    .iter()
                    .zip(&exact)
                    .map(|(&a, &b)| (f64::from(a) - b).powi(2))
                    .sum::<f64>()
            };
            let reference = squared_error(&expected).sqrt();
            let exact_norm = exact.iter().map(|x| x * x).sum::<f64>().sqrt();
            let laps = 16;
            let start = std::time::Instant::now();
            for _ in 0..laps {
                for &row in &rows {
                    std::hint::black_box(kernel.dot(row, &activation).unwrap());
                }
            }
            let control_us = start.elapsed().as_secs_f64() * 1e6 / (laps * rows.len()) as f64;
            for mode in [RowMode::Avx2, RowMode::Vnni] {
                if !mode.supported() {
                    continue;
                }
                let dot = select(mode).unwrap();
                let actual: Vec<_> = rows
                    .chunks_exact(4)
                    .flat_map(|rows| unsafe {
                        dot(tensor.kind, rows.try_into().unwrap(), activation.as_bytes())
                    })
                    .collect();
                let (ab, aa, bb) =
                    expected
                        .iter()
                        .zip(&actual)
                        .fold((0.0, 0.0, 0.0), |(ab, aa, bb), (&a, &b)| {
                            let (a, b) = (f64::from(a), f64::from(b));
                            (ab + a * b, aa + a * a, bb + b * b)
                        });
                let cosine = ab / (aa * bb).sqrt();
                let error = squared_error(&actual).sqrt();
                let start = std::time::Instant::now();
                for _ in 0..laps {
                    for rows in rows.chunks_exact(4) {
                        std::hint::black_box(unsafe {
                            dot(tensor.kind, rows.try_into().unwrap(), activation.as_bytes())
                        });
                    }
                }
                let actual_us = start.elapsed().as_secs_f64() * 1e6 / (laps * rows.len()) as f64;
                println!(
                    "{name} mode={} cosine={cosine:.9} relL2={:.9} baseline={:.9} us_per_row={actual_us:.3} control={control_us:.3}",
                    mode as u32,
                    error / exact_norm,
                    reference / exact_norm
                );
                assert!(
                    cosine >= 0.9999 && error <= 1.5 * reference + 1e-6 * exact_norm,
                    "{name}"
                );
            }
        }
    }
}
