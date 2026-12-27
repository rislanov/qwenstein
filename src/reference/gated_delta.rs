const HEAD_WIDTH: usize = 128;
const KEY_HEADS: usize = 16;
const VALUE_HEADS: usize = 32;
const KEY_WIDTH: usize = KEY_HEADS * HEAD_WIDTH;
pub const VALUE_WIDTH: usize = VALUE_HEADS * HEAD_WIDTH;
pub const QKV_WIDTH: usize = (2 * KEY_HEADS + VALUE_HEADS) * HEAD_WIDTH;
const TAPS: usize = 4;

pub struct DeltaWeights<'a> {
    /// Four oldest-to-newest taps per projected Q, K or V channel.
    pub convolution: &'a [f32; QKV_WIDTH * TAPS],
    pub decay_bias: &'a [f32; VALUE_HEADS],
    pub decay_coefficient: &'a [f32; VALUE_HEADS],
    pub output_norm: &'a [f32; HEAD_WIDTH],
    pub epsilon: f32,
}

pub struct DeltaInput<'a> {
    /// Original projections, before the causal convolution and SiLU.
    pub qkv: &'a [f32; QKV_WIDTH],
    pub output_gate: &'a [f32; VALUE_WIDTH],
    pub alpha: &'a [f32; VALUE_HEADS],
    pub beta: &'a [f32; VALUE_HEADS],
}

pub struct DeltaState {
    convolution: Box<[f32]>,
    // Each contiguous row is one value lane's coefficients over the key lanes.
    matrix: Box<[f32]>,
    filtered: Box<[f32; QKV_WIDTH]>,
    oldest: usize,
}

impl Default for DeltaState {
    fn default() -> Self {
        Self {
            convolution: vec![0.0; (TAPS - 1) * QKV_WIDTH].into_boxed_slice(),
            matrix: vec![0.0; VALUE_WIDTH * HEAD_WIDTH].into_boxed_slice(),
            filtered: Box::new([0.0; QKV_WIDTH]),
            oldest: 0,
        }
    }
}

impl DeltaState {
    #[cfg(feature = "ggml-cpu")]
    pub(crate) const CHECKPOINT_MATRIX_WORDS: usize = VALUE_WIDTH * HEAD_WIDTH;

    #[cfg(feature = "ggml-cpu")]
    pub(crate) const CHECKPOINT_WORDS: usize =
        Self::CHECKPOINT_MATRIX_WORDS + (TAPS - 1) * QKV_WIDTH;

    /// The caller synchronizes any resident matrix before capturing host words.
    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn capture_checkpoint(&self, data: &mut [f32]) -> usize {
        let (matrix, convolution) = data.split_at_mut(Self::CHECKPOINT_MATRIX_WORDS);
        matrix.copy_from_slice(&self.matrix);
        convolution.copy_from_slice(&self.convolution);
        self.oldest
    }

    pub fn reset(&mut self) {
        self.convolution.fill(0.0);
        self.matrix.fill(0.0);
        self.oldest = 0;
    }

    /// Scalar reference for one token between the input and output projections.
    pub fn step(
        &mut self,
        weights: &DeltaWeights<'_>,
        input: DeltaInput<'_>,
        output: &mut [f32; VALUE_WIDTH],
    ) {
        self.step_with(weights, input, output, scalar_silu, dot, correct_scalar);
    }

    #[cfg(feature = "ggml-cpu")]
    pub(crate) fn step_pinned(
        &mut self,
        weights: &DeltaWeights<'_>,
        input: DeltaInput<'_>,
        output: &mut [f32; VALUE_WIDTH],
        ops: &crate::quant::CpuOps,
    ) {
        let correct = correct_scalar;
        self.step_with(
            weights,
            input,
            output,
            |values| ops.silu_in_place(values),
            |left, right| ops.dot_f32(left, right),
            correct,
        );
    }

    fn step_with(
        &mut self,
        weights: &DeltaWeights<'_>,
        input: DeltaInput<'_>,
        output: &mut [f32; VALUE_WIDTH],
        activate: impl FnOnce(&mut [f32; QKV_WIDTH]),
        product: impl Fn(&[f32; HEAD_WIDTH], &[f32; HEAD_WIDTH]) -> f32,
        correct: impl Fn(&mut [f32; HEAD_WIDTH], &[f32; HEAD_WIDTH], f32),
    ) {
        self.filter(weights, input.qkv, activate);
        let query_scale = (HEAD_WIDTH as f32).sqrt().recip();
        let (keys_and_queries, values) = self.filtered.split_at(KEY_WIDTH * 2);
        let (queries, keys) = keys_and_queries.split_at(KEY_WIDTH);
        let queries = queries.as_chunks::<HEAD_WIDTH>().0;
        let keys = keys.as_chunks::<HEAD_WIDTH>().0;

        for (head, output_head) in output
            .as_chunks_mut::<HEAD_WIDTH>()
            .0
            .iter_mut()
            .enumerate()
        {
            let query = &queries[head % KEY_HEADS];
            let key = &keys[head % KEY_HEADS];
            let (decay, beta) = controls(weights, input.alpha[head], input.beta[head], head);
            let value_offset = head * HEAD_WIDTH;
            let matrix_offset = value_offset * HEAD_WIDTH;
            let head_matrix =
                &mut self.matrix[matrix_offset..matrix_offset + HEAD_WIDTH * HEAD_WIDTH];
            for (lane, row) in head_matrix
                .as_chunks_mut::<HEAD_WIDTH>()
                .0
                .iter_mut()
                .enumerate()
            {
                for cell in &mut *row {
                    *cell *= decay;
                }
                let residual = (values[value_offset + lane] - product(row, key)) * beta;
                correct(row, key, residual);
                output_head[lane] = product(row, query) * query_scale;
            }
            finish_head(
                weights,
                &input.output_gate[value_offset..][..HEAD_WIDTH],
                output_head,
            );
        }
    }

    fn filter(
        &mut self,
        weights: &DeltaWeights<'_>,
        qkv: &[f32; QKV_WIDTH],
        activate: impl FnOnce(&mut [f32; QKV_WIDTH]),
    ) {
        let history = TAPS - 1;
        for (channel, taps) in weights.convolution.as_chunks::<TAPS>().0.iter().enumerate() {
            let mut sum = 0.0;
            for (age, &tap) in taps[..history].iter().enumerate() {
                let slot = (self.oldest + age) % history;
                sum += tap * self.convolution[slot * QKV_WIDTH + channel];
            }
            sum += taps[history] * qkv[channel];
            self.filtered[channel] = sum;
        }
        activate(&mut self.filtered);
        let offset = self.oldest * QKV_WIDTH;
        self.convolution[offset..offset + QKV_WIDTH].copy_from_slice(qkv);
        self.oldest = (self.oldest + 1) % history;

        let width = HEAD_WIDTH as f32;
        let query_scale = width.sqrt().recip();
        let keys_and_queries = &mut self.filtered[..KEY_WIDTH * 2];
        for vector in keys_and_queries.as_chunks_mut::<HEAD_WIDTH>().0 {
            let rms_scale = rms_scale(vector, weights.epsilon / width);
            for lane in vector {
                *lane = (*lane * rms_scale) * query_scale;
            }
        }
    }
}

fn controls(weights: &DeltaWeights<'_>, alpha: f32, beta: f32, head: usize) -> (f32, f32) {
    let alpha = alpha + weights.decay_bias[head];
    let softplus = if alpha > 20.0 {
        alpha
    } else {
        alpha.exp().ln_1p()
    };
    (
        (softplus * weights.decay_coefficient[head]).exp(),
        sigmoid(beta),
    )
}

fn finish_head(weights: &DeltaWeights<'_>, gate: &[f32], output: &mut [f32; HEAD_WIDTH]) {
    let scale = rms_scale(output, weights.epsilon);
    for (lane, out) in output.iter_mut().enumerate() {
        *out = (*out * scale * weights.output_norm[lane]) * sigmoid(gate[lane]);
    }
}

fn correct_scalar(row: &mut [f32; HEAD_WIDTH], key: &[f32; HEAD_WIDTH], residual: f32) {
    for (cell, &k) in row.iter_mut().zip(key) {
        *cell = k.mul_add(residual, *cell);
    }
}

#[cfg(all(target_arch = "x86_64", test))]
#[target_feature(enable = "avx2,fma")]
unsafe fn correct_avx2(row: &mut [f32; HEAD_WIDTH], key: &[f32; HEAD_WIDTH], residual: f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let residual = _mm256_set1_ps(residual);
    for (cells, keys) in row
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(key.as_chunks::<8>().0)
    {
        // SAFETY: each slice is a live, disjoint, eight-lane array; the intrinsics permit misalignment.
        unsafe {
            let old = _mm256_loadu_ps(cells.as_ptr());
            let k = _mm256_loadu_ps(keys.as_ptr());
            _mm256_storeu_ps(cells.as_mut_ptr(), _mm256_fmadd_ps(k, residual, old));
        }
    }
}

fn scalar_silu(values: &mut [f32; QKV_WIDTH]) {
    for value in values {
        *value *= sigmoid(*value);
    }
}

fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

fn rms_scale(values: &[f32], epsilon: f32) -> f32 {
    let sum: f64 = values.iter().map(|&x| f64::from(x * x)).sum();
    let mean = (sum / HEAD_WIDTH as f64) as f32;
    (mean + epsilon).sqrt().recip()
}

fn dot(left: &[f32; HEAD_WIDTH], right: &[f32; HEAD_WIDTH]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| f64::from(a * b))
        .sum::<f64>() as f32
}

#[cfg(test)]
#[path = "gated_delta/tests.rs"]
mod tests;
