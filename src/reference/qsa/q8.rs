use super::*;
use crate::gguf::GgmlType;
#[cfg(test)]
use crate::quant::Activation;
use crate::quant::{CpuOps, RowKernel};

const SLAB_TOKENS: usize = 256;
const BLOCK_VALUES: usize = 32;
const BLOCK_BYTES: usize = 34;
const HEAD_BYTES: usize = HEAD_WIDTH / BLOCK_VALUES * BLOCK_BYTES;
#[cfg(test)]
const HEADS_PER_KV: usize = QUERY_HEADS / KV_HEADS;
pub const Q8_KV_BYTES_PER_TOKEN_LAYER: usize = HEAD_BYTES * KV_HEADS * 2;

type TokenRows = [[u8; HEAD_BYTES]; KV_HEADS];

// The native dot loads two-byte scales. Each packed head has an even stride.
#[repr(C, align(2))]
struct AlignedKeys(TokenRows);
const _: () = assert!(size_of::<AlignedKeys>() == size_of::<TokenRows>());

struct Slab {
    keys: Vec<AlignedKeys>,
    values: Vec<TokenRows>,
}

fn stored_rows(slabs: &[Slab], row: usize) -> (&TokenRows, &TokenRows) {
    let slab = &slabs[row / SLAB_TOKENS];
    let slot = row % SLAB_TOKENS;
    (&slab.keys[slot].0, &slab.values[slot])
}

impl Slab {
    fn allocate(tokens: usize) -> io::Result<Self> {
        let mut slab = Self {
            keys: Vec::new(),
            values: Vec::new(),
        };
        slab.keys
            .try_reserve_exact(tokens)
            .map_err(io::Error::other)?;
        slab.values
            .try_reserve_exact(tokens)
            .map_err(io::Error::other)?;
        Ok(slab)
    }
}

/// Optional CPU cache in the supplied K/V basis with separate, position-addressed Q8_0 slabs.
/// The pooled and open index keys keep the pinned F16 representation used by QsaState.
/// With `cuda-qsa-index` enabled this type is thread-bound, including CPU-only instances.
pub struct Q8QsaState {
    slabs: Vec<Slab>,
    limit: usize,
    rows: usize,
    pools: Vec<[u16; INDEX_WIDTH]>,
    raw_tail: [[u16; INDEX_WIDTH]; POOL - 1],
    encoder: RowKernel,
    ops: CpuOps,
}

impl Q8QsaState {
    pub fn new(limit: usize) -> io::Result<Self> {
        Ok(Self {
            slabs: Vec::new(),
            limit,
            rows: 0,
            pools: Vec::new(),
            raw_tail: [[0; INDEX_WIDTH]; POOL - 1],
            encoder: RowKernel::new(GgmlType::Q8_0, HEAD_WIDTH)?,
            ops: CpuOps::new()?,
        })
    }

    pub fn len(&self) -> usize {
        self.rows
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub(crate) fn reset(&mut self) {
        for slab in &mut self.slabs {
            slab.keys.clear();
            slab.values.clear();
        }
        self.rows = 0;
        self.pools.clear();
        self.raw_tail = [[0; INDEX_WIDTH]; POOL - 1];
    }

    pub(crate) fn covers_checkpoint(&self, position: usize) -> bool {
        self.rows >= position
            && self.pools.len() >= position / POOL
            && self.slabs.len() >= position.div_ceil(SLAB_TOKENS)
            && self
                .slabs
                .iter()
                .take(position.div_ceil(SLAB_TOKENS))
                .enumerate()
                .all(|(index, slab)| {
                    let required = (position - index * SLAB_TOKENS).min(SLAB_TOKENS);
                    slab.keys.len() >= required && slab.values.len() >= required
                })
    }

    pub(crate) fn checkpoint_tail(&self) -> RawIndexTail {
        self.raw_tail
    }

    pub(crate) fn restore_checkpoint(&mut self, position: usize, tail: RawIndexTail) {
        debug_assert!(self.covers_checkpoint(position));
        for (index, slab) in self.slabs.iter_mut().enumerate() {
            let retained = position
                .saturating_sub(index * SLAB_TOKENS)
                .min(SLAB_TOKENS);
            slab.keys.truncate(retained);
            slab.values.truncate(retained);
        }
        self.rows = position;
        self.pools.truncate(position / POOL);
        self.raw_tail = tail;
    }

    /// Appends both tensors and the index at the current position. The caller supplies
    /// keys after RoPE and any desired basis transform; this writer only changes storage.
    pub fn push(
        &mut self,
        key: &[[f32; HEAD_WIDTH]; KV_HEADS],
        value: &[[f32; HEAD_WIDTH]; KV_HEADS],
        index: [f32; INDEX_WIDTH],
        prepare_pool: impl FnOnce(usize, &mut [f32; INDEX_WIDTH]),
    ) -> io::Result<()> {
        self.push_with(key, value, index, prepare_pool, Slab::allocate)
    }

    fn push_with(
        &mut self,
        key: &[[f32; HEAD_WIDTH]; KV_HEADS],
        value: &[[f32; HEAD_WIDTH]; KV_HEADS],
        index: [f32; INDEX_WIDTH],
        prepare_pool: impl FnOnce(usize, &mut [f32; INDEX_WIDTH]),
        allocate_slab: impl FnOnce(usize) -> io::Result<Slab>,
    ) -> io::Result<()> {
        let position = self.rows;
        if position >= self.limit {
            return Err(invalid("QSA context capacity exceeded"));
        }

        let mut scratch = [0u32; HEAD_BYTES / size_of::<u32>()];
        let key = self.encode(key, &mut scratch)?;
        let value = self.encode(value, &mut scratch)?;
        let mut index = pack_index(&index)?;
        let pool_slot = position % POOL;
        if pool_slot == POOL - 1 {
            index =
                complete_index_pool(&self.raw_tail, &index, position - pool_slot, prepare_pool)?;
        }

        // A slab stays local until both K/V allocations and every reserve succeed.
        let slab_index = position / SLAB_TOKENS;
        let new_slab = if slab_index == self.slabs.len() {
            let slab = allocate_slab((self.limit - position).min(SLAB_TOKENS))?;
            self.slabs.try_reserve(1).map_err(io::Error::other)?;
            Some(slab)
        } else {
            None
        };
        if pool_slot == POOL - 1 {
            self.pools.try_reserve(1).map_err(io::Error::other)?;
        }

        if let Some(slab) = new_slab {
            self.slabs.push(slab);
        }
        let slab = &mut self.slabs[slab_index];
        slab.keys.push(AlignedKeys(key));
        slab.values.push(value);
        if pool_slot == POOL - 1 {
            self.pools.push(index);
        } else {
            self.raw_tail[pool_slot] = index;
        }
        self.rows += 1;
        Ok(())
    }

    fn encode(
        &self,
        row: &[[f32; HEAD_WIDTH]; KV_HEADS],
        scratch: &mut [u32],
    ) -> io::Result<TokenRows> {
        let mut stored = [[0; HEAD_BYTES]; KV_HEADS];
        for (head, stored) in row.iter().zip(&mut stored) {
            let encoded = self.encoder.encode(head, scratch)?;
            stored.copy_from_slice(encoded.as_bytes());
        }
        Ok(stored)
    }

    fn stored(&self, row: usize) -> (&TokenRows, &TokenRows) {
        stored_rows(&self.slabs, row)
    }

    fn select(
        &self,
        position: usize,
        index_query: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
        scratch: &mut QsaScratch,
    ) -> io::Result<()> {
        if position >= self.rows {
            return Err(invalid("invalid QSA query position"));
        }
        select_rows(&self.pools, position, index_query, scratch, |q, k| {
            self.ops.dot_f32(q, k)
        })
    }

    pub fn attend(
        &self,
        position: usize,
        index: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
        heads: &[[f32; HEAD_WIDTH]; QUERY_HEADS],
        scale: f32,
        scratch: &mut QsaScratch,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid("invalid QSA query scale"));
        }
        self.select(position, index, scratch)?;
        self.attend_selected_packed(
            QsaQuery {
                position,
                index,
                heads,
                scale,
            },
            &scratch.selected,
            output,
        )
    }

    pub(crate) fn attend_pinned(
        &mut self,
        query: QsaQuery<'_>,
        scratch: &mut QsaScratch,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        if !query.scale.is_finite() || query.scale <= 0.0 {
            return Err(invalid("invalid QSA query scale"));
        }
        self.select_pinned(query.position, query.index, scratch)?;
        self.attend_selected_packed(query, &scratch.selected, output)?;
        Ok(())
    }

    pub(crate) fn select_pinned(
        &mut self,
        position: usize,
        index: &[[f32; INDEX_WIDTH]; INDEX_HEADS],
        scratch: &mut QsaScratch,
    ) -> io::Result<()> {
        self.select(position, index, scratch)
    }

    fn attend_selected_packed(
        &self,
        query: QsaQuery<'_>,
        selected: &[usize],
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        let result = self.attend_selected::<true>(query, selected, output);
        result
    }

    fn attend_selected<const PACK_QUERY: bool>(
        &self,
        query: QsaQuery<'_>,
        selected: &[usize],
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        debug_assert!(!selected.is_empty());
        debug_assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
        debug_assert!(selected.last().copied().unwrap() <= query.position);
        let mut result = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
        let mut query_words = [0u32; HEAD_BYTES / size_of::<u32>()];
        for (head, target) in result.iter_mut().enumerate() {
            let q = &query.heads[head];
            let packed_query = PACK_QUERY
                .then(|| self.encoder.encode(q, &mut query_words))
                .transpose()?;
            let kv = head / (QUERY_HEADS / KV_HEADS);
            let mut max = f32::NEG_INFINITY;
            let mut denominator = 0.0;
            for &position in selected {
                let (keys, values) = self.stored(position);
                let dot = if let Some(activation) = &packed_query {
                    self.encoder.dot(&keys[kv], activation)?
                } else {
                    // Retain the FP32 query control for the original operator oracle.
                    q.iter().zip(decoded(&keys[kv])).map(|(&q, k)| q * k).sum()
                };
                let score = dot * query.scale;
                if !score.is_finite() {
                    return Err(invalid("QSA attention score is not finite"));
                }
                let next_max = max.max(score);
                let previous = (max - next_max).exp();
                let weight = (score - next_max).exp();
                // SAFETY: constructing this state checked AVX2 and FMA through CpuOps.
                unsafe { accumulate_q8_fma(target, &values[kv], previous, weight) };
                denominator = denominator * previous + weight;
                max = next_max;
            }
            let scale = denominator.recip();
            for value in target {
                *value *= scale;
            }
        }
        *output = result;
        Ok(())
    }
    #[cfg(test)]
    fn attend_selected_gqa(
        &self,
        query: QsaQuery<'_>,
        selected: &[usize],
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        self.gqa_view()
            .attend(query.heads, query.position, selected, query.scale, output)
    }

    #[cfg(test)]
    pub(crate) fn gqa_view(&self) -> Q8GqaView<'_> {
        Q8GqaView {
            slabs: &self.slabs,
            rows: self.rows,
            encoder: &self.encoder,
        }
    }
}

/// Immutable KV and row operators that can be shared with host attention workers.
#[cfg(test)]
pub(crate) struct Q8GqaView<'a> {
    slabs: &'a [Slab],
    rows: usize,
    encoder: &'a RowKernel,
}

#[cfg(test)]
impl Q8GqaView<'_> {
    pub(crate) fn attend(
        &self,
        heads: &[[f32; HEAD_WIDTH]; QUERY_HEADS],
        position: usize,
        selected: &[usize],
        scale: f32,
        output: &mut [[f32; HEAD_WIDTH]; QUERY_HEADS],
    ) -> io::Result<()> {
        self.check_selection(position, selected)?;
        let mut result = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
        for (kv, (targets, heads)) in result
            .as_chunks_mut::<HEADS_PER_KV>()
            .0
            .iter_mut()
            .zip(heads.as_chunks::<HEADS_PER_KV>().0)
            .enumerate()
        {
            self.attend_group(kv, selected, scale, heads, targets)?;
        }
        *output = result;
        Ok(())
    }

    fn check_selection(&self, position: usize, selected: &[usize]) -> io::Result<()> {
        if position >= self.rows || selected.last().is_none_or(|&row| row > position) {
            return Err(invalid("QSA selection is outside the visible prefix"));
        }
        debug_assert!(selected.windows(2).all(|pair| pair[0] < pair[1]));
        Ok(())
    }

    fn attend_group(
        &self,
        kv: usize,
        selected: &[usize],
        scale: f32,
        heads: &[[f32; HEAD_WIDTH]; HEADS_PER_KV],
        targets: &mut [[f32; HEAD_WIDTH]; HEADS_PER_KV],
    ) -> io::Result<()> {
        self.attend_group_with_dots::<false>(kv, selected, scale, heads, targets)
    }

    fn attend_group_with_dots<const BATCHED: bool>(
        &self,
        kv: usize,
        selected: &[usize],
        scale: f32,
        heads: &[[f32; HEAD_WIDTH]; HEADS_PER_KV],
        targets: &mut [[f32; HEAD_WIDTH]; HEADS_PER_KV],
    ) -> io::Result<()> {
        let mut query_words = [[0u32; HEAD_BYTES / size_of::<u32>()]; HEADS_PER_KV];
        let mut heads = heads.iter();
        let [a, b, c, d, e, f, g, h] = query_words
            .each_mut()
            .map(|words| self.encoder.encode(heads.next().unwrap(), words));
        let packed = [a?, b?, c?, d?, e?, f?, g?, h?];
        self.attend_packed_group::<BATCHED, HEADS_PER_KV>(kv, selected, scale, &packed, targets)
    }

    #[inline]
    fn attend_packed_group<const BATCHED: bool, const HEADS: usize>(
        &self,
        kv: usize,
        selected: &[usize],
        scale: f32,
        packed: &[Activation<'_>; HEADS],
        targets: &mut [[f32; HEAD_WIDTH]; HEADS],
    ) -> io::Result<()> {
        let mut maxima = [f32::NEG_INFINITY; HEADS];
        let mut denominators = [0.0; HEADS];
        for &position in selected {
            let (keys, values) = stored_rows(self.slabs, position);
            let mut coefficients = [(0.0, 0.0); HEADS];
            for head in 0..HEADS {
                let dot = self.encoder.dot(&keys[kv], &packed[head])?;
                let score = dot * scale;
                if !score.is_finite() {
                    return Err(invalid("QSA attention score is not finite"));
                }
                let next_max = maxima[head].max(score);
                let previous = (maxima[head] - next_max).exp();
                let weight = (score - next_max).exp();
                coefficients[head] = (previous, weight);
                denominators[head] = denominators[head] * previous + weight;
                maxima[head] = next_max;
            }
            // SAFETY: constructing this state checked AVX2 and FMA through CpuOps.
            unsafe { accumulate_q8_gqa(targets, &values[kv], coefficients) };
        }
        for (target, denominator) in targets.iter_mut().zip(denominators) {
            let scale = denominator.recip();
            for value in target {
                *value *= scale;
            }
        }
        Ok(())
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_q8_fma(
    target: &mut [f32; HEAD_WIDTH],
    values: &[u8; HEAD_BYTES],
    previous: f32,
    weight: f32,
) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    let previous = _mm256_set1_ps(previous);
    let weight = _mm256_set1_ps(weight);
    for (lanes, packed) in target
        .as_chunks_mut::<BLOCK_VALUES>()
        .0
        .iter_mut()
        .zip(values.as_chunks::<BLOCK_BYTES>().0)
    {
        let scale = _mm256_set1_ps(half(u16::from_le_bytes([packed[0], packed[1]])));
        for (out, codes) in lanes
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(packed[2..].as_chunks::<8>().0)
        {
            // SAFETY: every input and output slice has eight elements. The loads and store are unaligned.
            unsafe {
                let codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64(codes.as_ptr().cast()));
                let decoded = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(codes));
                let rescaled = _mm256_mul_ps(_mm256_loadu_ps(out.as_ptr()), previous);
                _mm256_storeu_ps(out.as_mut_ptr(), _mm256_fmadd_ps(decoded, weight, rescaled));
            }
        }
    }
}

#[cfg(test)]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_q8_gqa<const HEADS: usize>(
    targets: &mut [[f32; HEAD_WIDTH]; HEADS],
    values: &[u8; HEAD_BYTES],
    coefficients: [(f32, f32); HEADS],
) {
    use std::arch::x86_64::{
        _mm_loadl_epi64, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    let mut decoded = [_mm256_setzero_ps(); HEAD_WIDTH / 8];
    for (lanes, packed) in decoded
        .as_chunks_mut::<{ BLOCK_VALUES / 8 }>()
        .0
        .iter_mut()
        .zip(values.as_chunks::<BLOCK_BYTES>().0)
    {
        let scale = _mm256_set1_ps(half(u16::from_le_bytes([packed[0], packed[1]])));
        for (out, codes) in lanes.iter_mut().zip(packed[2..].as_chunks::<8>().0) {
            // SAFETY: codes has eight initialized bytes and the load is unaligned.
            let codes = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(codes.as_ptr().cast()) });
            *out = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(codes));
        }
    }
    for (target, (previous, weight)) in targets.iter_mut().zip(coefficients) {
        let previous = _mm256_set1_ps(previous);
        let weight = _mm256_set1_ps(weight);
        for (out, &value) in target.as_chunks_mut::<8>().0.iter_mut().zip(&decoded) {
            // SAFETY: out has eight initialized floats and the load and store are unaligned.
            unsafe {
                let rescaled = _mm256_mul_ps(_mm256_loadu_ps(out.as_ptr()), previous);
                _mm256_storeu_ps(out.as_mut_ptr(), _mm256_fmadd_ps(value, weight, rescaled));
            }
        }
    }
}

fn decoded(head: &[u8; HEAD_BYTES]) -> impl Iterator<Item = f32> {
    head.as_chunks::<BLOCK_BYTES>().0.iter().flat_map(|block| {
        let scale = half(u16::from_le_bytes([block[0], block[1]]));
        block[2..]
            .iter()
            .map(move |&code| scale * f32::from(code as i8))
    })
}

#[cfg(test)]
#[path = "q8_tests.rs"]
mod tests;
