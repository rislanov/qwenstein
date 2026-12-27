use std::{cmp::Ordering, collections::BinaryHeap, io};

pub const INDEX_WIDTH: usize = 128;
pub const INDEX_HEADS: usize = 4;
pub const HEAD_WIDTH: usize = 256;
pub const KV_HEADS: usize = 2;
pub const QUERY_HEADS: usize = 16;
pub(crate) const POOL: usize = 4;
#[cfg(feature = "ggml-cpu")]
pub(crate) type RawIndexTail = [[u16; INDEX_WIDTH]; POOL - 1];
pub(crate) const TOP_GROUPS: usize = 512;
const ROPE_LANES: usize = 64;

pub struct TextRope([(f32, f32); ROPE_LANES / 2]);

impl TextRope {
    /// Precompute a rotation shared by the attention and index heads at this text position.
    pub fn at(position: usize) -> Self {
        let ratio = 10_000_000.0f32.powf(-2.0 / ROPE_LANES as f32);
        let mut phase = position as f32;
        // All three IMRoPE position axes are equal for a text token.
        Self(std::array::from_fn(|_| {
            let rotation = phase.sin_cos();
            phase *= ratio;
            rotation
        }))
    }

    pub fn rotate(&self, row: &mut [f32]) -> io::Result<()> {
        let prefix = row
            .get_mut(..ROPE_LANES)
            .ok_or_else(|| invalid("Qwen4 rotary row is too short"))?;
        let (first, second) = prefix.split_at_mut(ROPE_LANES / 2);
        for ((x, y), &(sin, cos)) in first.iter_mut().zip(second).zip(&self.0) {
            let (a, b) = (*x, *y);
            *x = a * cos - b * sin;
            *y = a * sin + b * cos;
        }
        Ok(())
    }
}

pub struct F16Kv {
    pub key: [[u16; HEAD_WIDTH]; KV_HEADS],
    pub value: [[u16; HEAD_WIDTH]; KV_HEADS],
}

#[cfg(target_arch = "x86_64")]
impl F16Kv {
    pub fn from_f32(
        key: &[[f32; HEAD_WIDTH]; KV_HEADS],
        value: &[[f32; HEAD_WIDTH]; KV_HEADS],
    ) -> io::Result<Self> {
        if !std::is_x86_feature_detected!("f16c") || !std::is_x86_feature_detected!("avx") {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "F16C and AVX required for F16 KV packing",
            ));
        }
        if key
            .iter()
            .chain(value)
            .flatten()
            .any(|v| !v.is_finite() || v.abs() >= 65_520.0)
        {
            return Err(invalid("QSA row cannot be represented as finite F16"));
        }
        fn pack(row: &[[f32; HEAD_WIDTH]; KV_HEADS]) -> [[u16; HEAD_WIDTH]; KV_HEADS] {
            use std::arch::x86_64::{_mm_storeu_si128, _mm256_cvtps_ph, _mm256_loadu_ps};
            let mut packed = [[0; HEAD_WIDTH]; KV_HEADS];
            for (source, target) in row.iter().zip(&mut packed) {
                let pairs = source
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(target.as_chunks_mut::<8>().0);
                for (floats, words) in pairs {
                    // SAFETY: the caller checked AVX/F16C, each array has eight elements,
                    // and these loads and stores do not require aligned pointers.
                    unsafe {
                        let bits = _mm256_cvtps_ph::<0>(_mm256_loadu_ps(floats.as_ptr()));
                        _mm_storeu_si128(words.as_mut_ptr().cast(), bits);
                    }
                }
            }
            packed
        }
        Ok(Self {
            key: pack(key),
            value: pack(value),
        })
    }
}

pub struct QsaState {
    rows: Vec<F16Kv>,
    pools: Vec<[u16; INDEX_WIDTH]>,
    raw_tail: [[u16; INDEX_WIDTH]; POOL - 1],
    limit: usize,
}

pub struct QsaScratch {
    selected: Vec<usize>,
    top: BinaryHeap<Rank>,
}

impl Default for QsaScratch {
    fn default() -> Self {
        Self {
            selected: Vec::with_capacity(POOL * TOP_GROUPS + POOL - 1),
            top: BinaryHeap::with_capacity(TOP_GROUPS),
        }
    }
}

#[derive(Clone, Copy)]
struct Rank {
    group: usize,
    score: f32,
}

impl Ord for Rank {
    fn cmp(&self, other: &Self) -> Ordering {
        // The least desirable option sorts first in the max heap.
        other
            .score
            .total_cmp(&self.score)
            .then(self.group.cmp(&other.group))
    }
}

impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Rank {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Rank {}

impl QsaScratch {
    pub fn selected_rows(&self) -> &[usize] {
        &self.selected
    }
}

pub(crate) struct QsaQuery<'a> {
    pub(crate) position: usize,
    pub(crate) index: &'a [[f32; INDEX_WIDTH]; INDEX_HEADS],
    pub(crate) heads: &'a [[f32; HEAD_WIDTH]; QUERY_HEADS],
    pub(crate) scale: f32,
}

impl QsaState {
    pub fn new(limit: usize) -> Self {
        Self {
            rows: Vec::new(),
            pools: Vec::new(),
            raw_tail: [[0; INDEX_WIDTH]; POOL - 1],
            limit,
        }
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn reset(&mut self) {
        *self = Self::new(self.limit);
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn covers_checkpoint(&self, position: usize) -> bool {
        self.rows.len() >= position && self.pools.len() >= position / POOL
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn checkpoint_tail(&self) -> RawIndexTail {
        self.raw_tail
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn restore_checkpoint(&mut self, position: usize, tail: RawIndexTail) {
        debug_assert!(self.covers_checkpoint(position));
        self.rows.truncate(position);
        self.pools.truncate(position / POOL);
        self.raw_tail = tail;
    }

    /// Append rotated F16 keys, F16 values and one unnormalized index key.
    /// At a pool boundary, prepare its mean using the first member's position.
    pub fn push(
        &mut self,
        row: F16Kv,
        index: [f32; INDEX_WIDTH],
        prepare_pool: impl FnOnce(usize, &mut [f32; INDEX_WIDTH]),
    ) -> io::Result<()> {
        let position = self.rows.len();
        if position >= self.limit {
            return Err(invalid("QSA context capacity exceeded"));
        }
        if row
            .key
            .iter()
            .chain(&row.value)
            .flatten()
            .any(|&bits| bits & 0x7c00 == 0x7c00)
        {
            return Err(invalid("QSA row contains a non-finite element"));
        }
        let index = pack_index(&index)?;
        self.rows.try_reserve(1).map_err(io::Error::other)?;
        let slot = position % POOL;
        if slot == POOL - 1 {
            self.pools.try_reserve(1).map_err(io::Error::other)?;
            self.pools.push(complete_index_pool(
                &self.raw_tail,
                &index,
                position - slot,
                prepare_pool,
            )?);
        } else {
            self.raw_tail[slot] = index;
        }
        self.rows.push(row);
        Ok(())
    }

    pub fn attend(
        &self,
        position: usize,
        index_query: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
        query: &[[f32; HEAD_WIDTH]; QUERY_HEADS],
        query_scale: f32,
        scratch: &mut QsaScratch,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        Self::attend_with::<false>(
            &self.rows,
            QsaQuery {
                position,
                index: index_query,
                heads: query,
                scale: query_scale,
            },
            scratch,
            output,
            |key, query| query.iter().zip(key).map(|(&q, &k)| q * half(k)).sum(),
            |position, queries, scratch| self.select(position, queries, scratch, scalar_index_dot),
            |output, values, reweight, weight| {
                for (out, &word) in output.iter_mut().zip(values) {
                    *out = *out * reweight + weight * half(word);
                }
            },
        )
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn attend_pinned(
        &mut self,
        query: QsaQuery<'_>,
        scratch: &mut QsaScratch,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
        ops: &crate::quant::CpuOps,
    ) -> io::Result<()> {
        let pools = &self.pools;
        Self::attend_with::<true>(
            &self.rows,
            query,
            scratch,
            output,
            |key, query| ops.dot_f16_f32(key, query),
            |position, queries, scratch| {
                select_rows(pools, position, queries, scratch, |q, k| ops.dot_f32(q, k))
            },
            |output, values, reweight, weight| {
                // SAFETY: CpuOps initialization checked AVX2, FMA and F16C.
                unsafe { accumulate_f16_fma(output, values, reweight, weight) }
            },
        )
    }

    fn attend_with<const PINNED: bool>(
        rows: &[F16Kv],
        query: QsaQuery<'_>,
        scratch: &mut QsaScratch,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
        product: impl Fn(&[u16; HEAD_WIDTH], &[f32; HEAD_WIDTH]) -> f32,
        select: impl FnOnce(
            usize,
            &[[f32; INDEX_WIDTH]; INDEX_HEADS],
            &mut QsaScratch,
        ) -> io::Result<()>,
        accumulate: impl Fn(&mut [f32; HEAD_WIDTH], &[u16; HEAD_WIDTH], f32, f32),
    ) -> io::Result<()> {
        if query.position >= rows.len() || !query.scale.is_finite() || query.scale <= 0.0 {
            return Err(invalid("invalid QSA query position or scale"));
        }
        select(query.position, query.index, scratch)?;
        // Match the six-thread pinned CPU reference's scalar-decode F16 split-KV
        // schedule. llama.cpp pads the active cache view to 256 rows.
        let padded_rows = (query.position + 1).next_multiple_of(256);
        let chunks = if PINNED && padded_rows >= 512 { 6 } else { 1 };
        let chunk_width = padded_rows.div_ceil(chunks);
        let mut result = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
        for (head, output_head) in result.iter_mut().enumerate() {
            let kv = head / (QUERY_HEADS / KV_HEADS);
            let mut combined_max = f32::NEG_INFINITY;
            let mut denom = 0.0;
            let mut pending = scratch.selected.as_slice();
            for chunk in 0..chunks {
                let end = (chunk + 1) * chunk_width;
                let count = pending.partition_point(|&position| position < end);
                let (positions, rest) = pending.split_at(count);
                pending = rest;
                if positions.is_empty() {
                    continue;
                }
                let mut partial = [0.0; HEAD_WIDTH];
                let lanes = if chunks == 1 {
                    &mut *output_head
                } else {
                    &mut partial
                };
                let mut max = f32::NEG_INFINITY;
                let mut sum = 0.0;
                for &position in positions {
                    let row = &rows[position];
                    let score = product(&row.key[kv], &query.heads[head]) * query.scale;
                    if !score.is_finite() {
                        return Err(invalid("QSA attention score is not finite"));
                    }
                    let next_max = max.max(score);
                    let reweight = (max - next_max).exp();
                    let weight = (score - next_max).exp();
                    accumulate(lanes, &row.value[kv], reweight, weight);
                    sum = sum * reweight + weight;
                    max = next_max;
                }
                if chunks == 1 {
                    denom = sum;
                    break;
                }
                let next_max = combined_max.max(max);
                let scale_old = (combined_max - next_max).exp();
                let scale_new = (max - next_max).exp();
                for (out, value) in output_head.iter_mut().zip(partial) {
                    *out = *out * scale_old + value * scale_new;
                }
                denom = denom * scale_old + sum * scale_new;
                combined_max = next_max;
            }
            if PINNED {
                // GGML rounds the reciprocal before scaling each accumulator lane.
                let reciprocal = denom.recip();
                for out in output_head {
                    *out *= reciprocal;
                }
            } else {
                for out in output_head {
                    *out /= denom;
                }
            }
        }
        *output = result;
        Ok(())
    }

    fn select(
        &self,
        position: usize,
        queries: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
        scratch: &mut QsaScratch,
        index_dot: impl Fn(&[f32; INDEX_WIDTH], &[f32; INDEX_WIDTH]) -> f32,
    ) -> io::Result<()> {
        select_rows(&self.pools, position, queries, scratch, index_dot)
    }
}

#[cfg(feature = "ggml-cpu")]
#[target_feature(enable = "avx,fma,f16c")]
unsafe fn accumulate_f16_fma(
    output: &mut [f32; HEAD_WIDTH],
    values: &[u16; HEAD_WIDTH],
    reweight: f32,
    weight: f32,
) {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_storeu_ps,
    };

    let reweight = _mm256_set1_ps(reweight);
    let weight = _mm256_set1_ps(weight);
    for (target, source) in output
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(values.as_chunks::<8>().0)
    {
        // SAFETY: each source and destination has eight elements; these accesses are unaligned.
        unsafe {
            let previous = _mm256_mul_ps(_mm256_loadu_ps(target.as_ptr()), reweight);
            let value = _mm256_cvtph_ps(_mm_loadu_si128(source.as_ptr().cast()));
            _mm256_storeu_ps(
                target.as_mut_ptr(),
                _mm256_fmadd_ps(value, weight, previous),
            );
        }
    }
}

fn complete_index_pool(
    tail: &[[u16; INDEX_WIDTH]; POOL - 1],
    index: &[u16; INDEX_WIDTH],
    position: usize,
    prepare_pool: impl FnOnce(usize, &mut [f32; INDEX_WIDTH]),
) -> io::Result<[u16; INDEX_WIDTH]> {
    let mut mean = std::array::from_fn(|lane| {
        (half(tail[0][lane]) + half(tail[1][lane]) + half(tail[2][lane]) + half(index[lane]))
            / POOL as f32
    });
    prepare_pool(position, &mut mean);
    pack_index(&mean)
}

fn select_rows(
    pools: &[[u16; INDEX_WIDTH]],
    position: usize,
    queries: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
    scratch: &mut QsaScratch,
    index_dot: impl Fn(&[f32; INDEX_WIDTH], &[f32; INDEX_WIDTH]) -> f32,
) -> io::Result<()> {
    scratch.selected.clear();
    scratch.top.clear();
    let visible = (position + 1) / POOL;
    if visible <= TOP_GROUPS {
        scratch.selected.extend(0..=position);
        return Ok(());
    }

    let pools = &pools[..visible];
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
        return select_rows_with_unpack(pools, position, queries, scratch, index_dot, |key| {
            // SAFETY: AVX and F16C were checked once before scanning the pools.
            unsafe { unpack_index_f16c(key) }
        });
    }
    select_rows_with_unpack(pools, position, queries, scratch, index_dot, |key| {
        key.map(half)
    })
}

fn select_rows_with_unpack(
    pools: &[[u16; INDEX_WIDTH]],
    position: usize,
    queries: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
    scratch: &mut QsaScratch,
    index_dot: impl Fn(&[f32; INDEX_WIDTH], &[f32; INDEX_WIDTH]) -> f32,
    unpack: impl Fn(&[u16; INDEX_WIDTH]) -> [f32; INDEX_WIDTH],
) -> io::Result<()> {
    let scale = (INDEX_WIDTH as f32).sqrt().recip();
    for (group, key) in pools.iter().enumerate() {
        let key = unpack(key);
        let mut score = 0.0;
        for query in queries {
            let dot = index_dot(query, &key);
            if !dot.is_finite() {
                return Err(invalid("QSA index score is not finite"));
            }
            if dot > 0.0 {
                score += dot * scale;
            }
        }
        if !score.is_finite() {
            return Err(invalid("QSA index score is not finite"));
        }
        push_rank(scratch, Rank { group, score });
    }
    finish_rows(scratch, pools.len(), position);
    Ok(())
}

fn push_rank(scratch: &mut QsaScratch, rank: Rank) {
    if scratch.top.len() < TOP_GROUPS {
        scratch.top.push(rank);
    } else if let Some(mut worst) = scratch.top.peek_mut()
        && rank < *worst
    {
        *worst = rank;
    }
}

fn finish_rows(scratch: &mut QsaScratch, visible: usize, position: usize) {
    for rank in &scratch.top {
        let first = rank.group * POOL;
        scratch.selected.extend(first..first + POOL);
    }
    scratch.selected.sort_unstable();
    scratch.selected.extend(visible * POOL..=position);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn unpack_index_f16c(words: &[u16; INDEX_WIDTH]) -> [f32; INDEX_WIDTH] {
    use std::arch::x86_64::{_mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};

    let mut decoded = [0.0; INDEX_WIDTH];
    for (source, target) in words
        .as_chunks::<8>()
        .0
        .iter()
        .zip(decoded.as_chunks_mut::<8>().0)
    {
        // SAFETY: each source and destination has eight elements and the intrinsics use unaligned access.
        unsafe {
            _mm256_storeu_ps(
                target.as_mut_ptr(),
                _mm256_cvtph_ps(_mm_loadu_si128(source.as_ptr().cast())),
            );
        }
    }
    decoded
}

fn scalar_index_dot(query: &[f32; INDEX_WIDTH], key: &[f32; INDEX_WIDTH]) -> f32 {
    query.iter().zip(key).map(|(&q, &k)| q * k).sum()
}

fn pack_index(values: &[f32; INDEX_WIDTH]) -> io::Result<[u16; INDEX_WIDTH]> {
    let mut packed = [0; INDEX_WIDTH];
    for (bits, &value) in packed.iter_mut().zip(values) {
        if !value.is_finite() || value.abs() >= 65_520.0 {
            return Err(invalid("QSA index cannot be represented as finite F16"));
        }
        *bits = round_half_finite(value);
    }
    Ok(packed)
}

fn round_half_finite(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let magnitude = bits & 0x7fff_ffff;
    let exponent = magnitude >> 23;
    if exponent < 102 {
        return sign;
    }
    let (significand, shift) = if exponent < 113 {
        // In the half subnormal range the implicit FP32 leading bit is part of the result.
        ((magnitude & 0x7f_ffff) | 0x80_0000, 126 - exponent)
    } else {
        (magnitude - (112 << 23), 13)
    };
    let truncated = significand >> shift;
    let halfway = 1 << (shift - 1);
    let remainder = significand & ((1 << shift) - 1);
    let increment = remainder > halfway || (remainder == halfway && truncated & 1 != 0);
    sign | (truncated + u32::from(increment)) as u16
}

fn half(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 31);
    let mantissa = u32::from(bits & 1023);
    if exponent == 0 {
        return (mantissa as f32 * f32::from_bits(103 << 23)).copysign(f32::from_bits(sign));
    }
    f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
#[path = "qsa/tests.rs"]
mod tests;

#[cfg(feature = "ggml-cpu")]
#[path = "qsa/q8.rs"]
mod q8;
#[cfg(feature = "ggml-cpu")]
pub use q8::{Q8_KV_BYTES_PER_TOKEN_LAYER, Q8QsaState};
