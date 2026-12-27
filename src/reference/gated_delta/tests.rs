use super::*;

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_correction_has_the_same_rounding_as_scalar_fma() {
    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return;
    }
    let key: [f32; HEAD_WIDTH] = std::array::from_fn(|i| {
        [1.0 + f32::EPSILON, -1.0, 0.0, -0.0, f32::from_bits(1), 0.3][i % 6]
    });
    for residual in [1.0 - f32::EPSILON, -0.5, 0.0, -0.0] {
        let mut actual = std::array::from_fn(|i| [-1.0, 1.0, -0.0, 0.0, 0.2][i % 5]);
        let expected = std::array::from_fn(|i| key[i].mul_add(residual, actual[i]));
        // SAFETY: the host feature guards above cover the AVX2 and FMA intrinsics.
        unsafe { correct_avx2(&mut actual, &key, residual) };
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
fn value_head_uses_modulo_key_head_and_decays_before_correcting() {
    let mut state = DeltaState::default();
    let mut kernel = [0.0; QKV_WIDTH * TAPS];
    for taps in kernel.as_chunks_mut::<TAPS>().0 {
        taps[3] = 1.0;
    }
    let weights = DeltaWeights {
        convolution: &kernel,
        decay_bias: &[0.0; VALUE_HEADS],
        decay_coefficient: &[-1.0; VALUE_HEADS],
        output_norm: &[1.0; HEAD_WIDTH],
        epsilon: 1e-6,
    };
    let mut qkv = [0.0; QKV_WIDTH];
    let mut output = [0.0; VALUE_WIDTH];
    let key = HEAD_WIDTH + 3;
    let value = 17 * HEAD_WIDTH + 7;
    qkv[key] = 2.0;
    qkv[KEY_WIDTH + key] = 2.0;
    for (v, want_state, want_out) in [(1.0, 0.36552923, 5.338974), (3.0, 1.5202433, 5.636909)] {
        qkv[2 * KEY_WIDTH + value] = v;
        state.step(
            &weights,
            DeltaInput {
                qkv: &qkv,
                output_gate: &[0.0; VALUE_WIDTH],
                alpha: &[0.0; VALUE_HEADS],
                beta: &[0.0; VALUE_HEADS],
            },
            &mut output,
        );
        assert!((state.matrix[value * HEAD_WIDTH + 3] - want_state).abs() < 1e-6);
        assert!((output[value] - want_out).abs() < 1e-5);
        assert_eq!(output.iter().filter(|lane| **lane != 0.0).count(), 1);
    }
}

#[test]
fn causal_history_wraps_in_order_and_reset_discards_it() {
    let mut state = DeltaState::default();
    let mut kernel = [0.0; QKV_WIDTH * TAPS];
    kernel[..TAPS].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let weights = DeltaWeights {
        convolution: &kernel,
        decay_bias: &[0.0; VALUE_HEADS],
        decay_coefficient: &[-1.0; VALUE_HEADS],
        output_norm: &[1.0; HEAD_WIDTH],
        epsilon: 1e-6,
    };
    let mut qkv = [0.0; QKV_WIDTH];
    let mut output = [0.0; VALUE_WIDTH];
    for (raw, tail) in [
        (1.0, [0.0, 0.0, 1.0]),
        (2.0, [0.0, 1.0, 2.0]),
        (3.0, [1.0, 2.0, 3.0]),
        (4.0, [2.0, 3.0, 4.0]),
    ] {
        qkv[0] = raw;
        state.step(
            &weights,
            DeltaInput {
                qkv: &qkv,
                output_gate: &[0.0; VALUE_WIDTH],
                alpha: &[0.0; VALUE_HEADS],
                beta: &[0.0; VALUE_HEADS],
            },
            &mut output,
        );
        for (age, expected) in tail.into_iter().enumerate() {
            assert_eq!(
                state.convolution[((state.oldest + age) % (TAPS - 1)) * QKV_WIDTH],
                expected
            );
        }
    }
    state.matrix[0] = 2.0;
    state.reset();
    assert_eq!(state.oldest, 0);
    assert!(
        state
            .convolution
            .iter()
            .chain(&*state.matrix)
            .all(|x| *x == 0.0)
    );
}

#[test]
fn causal_convolution_and_matrix_match_f64_reference_at_each_token() {
    let channels = [
        0,
        1,
        KEY_WIDTH,
        KEY_WIDTH + 1,
        2 * KEY_WIDTH,
        2 * KEY_WIDTH + 1,
    ];
    let mut kernel = [0.0; QKV_WIDTH * TAPS];
    for channel in channels {
        kernel[channel * TAPS..(channel + 1) * TAPS].copy_from_slice(&[0.25, -0.5, 0.75, 1.0]);
    }
    let mut norm = [1.0; HEAD_WIDTH];
    norm[..2].copy_from_slice(&[1.3, -0.8]);
    let weights = DeltaWeights {
        convolution: &kernel,
        decay_bias: &[0.15; VALUE_HEADS],
        decay_coefficient: &[-0.7; VALUE_HEADS],
        output_norm: &norm,
        epsilon: 1e-6,
    };
    let sequence = [
        [0.2, -0.6, 0.8, -1.0, 1.0, 0.3],
        [-0.1, 0.5, -0.4, 0.2, 0.3, 1.2],
        [0.8, 0.3, 0.1, 0.8, -0.4, 0.9],
        [1.3, -0.6, -0.9, 0.3, 0.5, -0.2],
        [-0.1, 0.4, 0.7, -0.8, 1.5, 0.1],
    ];
    let alpha = [0.1, -0.4, 0.8, -1.2, 0.1];
    let beta = [-0.6, 0.3, 1.0, -0.2, 0.2];
    // Independently computed in FP64 with a two-by-two matrix per active head.
    let matrices = [
        [0.232_874_72, -0.113_463_72, 0.054_895_66, -0.026_746_852],
        [0.330_990_4, -0.396_744_1, 0.343_955_34, -0.580_144_64],
        [0.141_116_37, -0.193_884_94, -0.073_216_48, 0.944_425_94],
        [0.043_355_45, -0.009_709_708, 0.085_183_76, 0.465_477],
        [-0.206_239_25, -1.038_829_1, 0.026_805_086, 0.167_079_28],
    ];
    let outputs = [
        [8.203_561, -0.757_921_8],
        [-2.120_093, 2.984_703_3],
        [-1.202_665_6, -3.772_580_9],
        [3.176_982_2, -0.573_665_8],
        [-4.670_683, -0.127_448_19],
    ];
    let mut output_gate = [0.0; VALUE_WIDTH];
    output_gate[..2].copy_from_slice(&[0.7, -0.3]);
    let mut state = DeltaState::default();
    let mut output = [0.0; VALUE_WIDTH];
    for token in 0..sequence.len() {
        let mut qkv = [0.0; QKV_WIDTH];
        for (channel, projected) in channels.into_iter().zip(sequence[token]) {
            qkv[channel] = projected;
        }
        state.step(
            &weights,
            DeltaInput {
                qkv: &qkv,
                output_gate: &output_gate,
                alpha: &[alpha[token]; VALUE_HEADS],
                beta: &[beta[token]; VALUE_HEADS],
            },
            &mut output,
        );
        for (cell, want) in [0, 1, HEAD_WIDTH, HEAD_WIDTH + 1]
            .into_iter()
            .zip(matrices[token])
        {
            assert!(
                (state.matrix[cell] - want).abs() < 2e-6,
                "token {token}, matrix cell {cell}"
            );
        }
        for (lane, (got, want)) in output.into_iter().zip(outputs[token]).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "token {token}, output lane {lane}"
            );
        }
        assert!(output[2..].iter().all(|value| *value == 0.0));
    }
}

#[test]
#[ignore = "requires the pinned GGML fixture from benchmarks/m5/reference.py"]
fn pinned_ggml_outputs_and_each_state_match_across_chunk_cuts() {
    const TOKENS: usize = 5;
    let fixture = std::path::PathBuf::from(std::env::var_os("QWENSTEIN_GDN_FIXTURE").unwrap());
    let read = |name| {
        let payload = std::fs::read(fixture.join(format!("{name}.f32"))).unwrap();
        let (floats, trailing) = payload.as_chunks::<4>();
        assert!(trailing.is_empty(), "{name} is not a packed F32 array");
        floats
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let qkv = read("qkv");
    let taps = read("taps");
    let alpha = read("alpha");
    let beta = read("beta");
    let gate = read("gate");
    let bias = read("bias");
    let coefficient = read("coefficient");
    let norm = read("norm");
    let expected_out = read("output");
    let expected_states = read("states_newest_first");
    assert_eq!(expected_out.len(), TOKENS * VALUE_WIDTH);
    let state_width = VALUE_WIDTH * HEAD_WIDTH;
    assert_eq!(expected_states.len(), TOKENS * state_width);

    let weights = DeltaWeights {
        convolution: taps.as_slice().try_into().unwrap(),
        decay_bias: bias.as_slice().try_into().unwrap(),
        decay_coefficient: coefficient.as_slice().try_into().unwrap(),
        output_norm: norm.as_slice().try_into().unwrap(),
        epsilon: 1e-6,
    };
    let mut state = DeltaState::default();
    #[cfg(feature = "ggml-cpu")]
    let ops = crate::quant::CpuOps::new().unwrap();
    for chunk in [5, 2, 1] {
        state.reset();
        #[cfg(feature = "ggml-cpu")]
        let mut scalar = DeltaState::default();
        let mut max_output_error = 0.0f32;
        let mut max_state_error = 0.0f32;
        let mut output = [0.0; VALUE_WIDTH];
        for start in (0..TOKENS).step_by(chunk) {
            for token in start..(start + chunk).min(TOKENS) {
                let input = || DeltaInput {
                    qkv: qkv[token * QKV_WIDTH..(token + 1) * QKV_WIDTH]
                        .try_into()
                        .unwrap(),
                    output_gate: gate[token * VALUE_WIDTH..(token + 1) * VALUE_WIDTH]
                        .try_into()
                        .unwrap(),
                    alpha: alpha[token * VALUE_HEADS..(token + 1) * VALUE_HEADS]
                        .try_into()
                        .unwrap(),
                    beta: beta[token * VALUE_HEADS..(token + 1) * VALUE_HEADS]
                        .try_into()
                        .unwrap(),
                };
                #[cfg(feature = "ggml-cpu")]
                {
                    state.step_pinned(&weights, input(), &mut output, &ops);
                    let mut scalar_output = [0.0; VALUE_WIDTH];
                    scalar.step_with(
                        &weights,
                        input(),
                        &mut scalar_output,
                        |values| ops.silu_in_place(values),
                        |left, right| ops.dot_f32(left, right),
                        correct_scalar,
                    );
                    assert_eq!(state.oldest, scalar.oldest);
                    assert!(
                        same_bits(&state.matrix, &scalar.matrix),
                        "chunk {chunk}, token {token}, matrix"
                    );
                    assert!(
                        same_bits(&state.convolution, &scalar.convolution),
                        "chunk {chunk}, token {token}, convolution"
                    );
                    assert!(
                        same_bits(&state.filtered[..], &scalar.filtered[..]),
                        "chunk {chunk}, token {token}, filtered"
                    );
                    assert!(
                        same_bits(&output, &scalar_output),
                        "chunk {chunk}, token {token}, output"
                    );
                }
                #[cfg(not(feature = "ggml-cpu"))]
                state.step(&weights, input(), &mut output);

                for age in 0..TAPS - 1 {
                    let slot = (state.oldest + age) % (TAPS - 1);
                    let row = &state.convolution[slot * QKV_WIDTH..(slot + 1) * QKV_WIDTH];
                    if let Some(previous) = (token + age).checked_sub(TAPS - 2) {
                        assert_eq!(row, &qkv[previous * QKV_WIDTH..(previous + 1) * QKV_WIDTH]);
                    } else {
                        assert!(row.iter().all(|&value| value == 0.0));
                    }
                }
                let snapshot = (TOKENS - 1 - token) * state_width;
                max_state_error = max_state_error.max(max_error(
                    &state.matrix,
                    &expected_states[snapshot..snapshot + state_width],
                ));
                max_output_error = max_output_error.max(max_error(
                    &output,
                    &expected_out[token * VALUE_WIDTH..(token + 1) * VALUE_WIDTH],
                ));
            }
        }
        println!(
            "chunk={chunk} state_max_abs={max_state_error:e} output_max_abs={max_output_error:e}"
        );
        assert!(max_state_error <= 2e-6);
        assert!(max_output_error <= 1e-5);
    }
}

#[cfg(feature = "ggml-cpu")]
fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn max_error(actual: &[f32], reference: &[f32]) -> f32 {
    actual
        .iter()
        .zip(reference)
        .map(|(&a, &r)| {
            assert!(a.is_finite() && r.is_finite());
            (a - r).abs()
        })
        .fold(0.0, f32::max)
}
