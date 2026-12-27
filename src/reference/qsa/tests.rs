use super::*;

fn row(value: [u16; KV_HEADS]) -> F16Kv {
    let mut key = [[0; HEAD_WIDTH]; KV_HEADS];
    key[0][0] = value[0];
    key[1][0] = value[1];
    F16Kv { key, value: key }
}

#[test]
fn causal_selection_uses_only_complete_visible_pools_and_partial_tail() {
    let mut state = QsaState::new(6);
    let mut completed = Vec::new();
    for token in 0..6 {
        state
            .push(
                row([0; KV_HEADS]),
                [token as f32; INDEX_WIDTH],
                |first, pool| {
                    completed.push((first, pool[0]));
                },
            )
            .unwrap();
    }
    assert_eq!(completed, [(0, 1.5)]);
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    let mut scratch = QsaScratch::default();
    for position in 0..=5 {
        state
            .attend(
                position,
                &[[0.0; INDEX_WIDTH]; INDEX_HEADS],
                &[[0.0; HEAD_WIDTH]; QUERY_HEADS],
                1.0,
                &mut scratch,
                &mut output,
            )
            .unwrap();
        assert_eq!(scratch.selected_rows(), (0..=position).collect::<Vec<_>>());
    }
    assert!(
        state
            .push(row([0; KV_HEADS]), [0.0; INDEX_WIDTH], |_, _| {})
            .is_err()
    );
}

#[test]
fn sparse_top_groups_are_causal_and_break_ties_by_position() {
    let position = TOP_GROUPS * POOL + 6;
    let mut state = QsaState::new(position + 2);
    for token in 0..=position + 1 {
        let mut index = [0.0; INDEX_WIDTH];
        index[0] = if token / POOL == TOP_GROUPS {
            10.0
        } else {
            1.0
        };
        let value = if token / POOL == TOP_GROUPS - 1 || token > position {
            0x7bff
        } else {
            0x3c00
        };
        state
            .push(row([value; KV_HEADS]), index, |_, _| {})
            .unwrap();
    }
    let mut query = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
    query[0][0] = 1.0;
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    let mut scratch = QsaScratch::default();
    state
        .attend(
            position,
            &query,
            &[[0.0; HEAD_WIDTH]; QUERY_HEADS],
            1.0,
            &mut scratch,
            &mut output,
        )
        .unwrap();
    let expected: Vec<_> = (0..(TOP_GROUPS - 1) * POOL)
        .chain(TOP_GROUPS * POOL..=position)
        .collect();
    assert_eq!(scratch.selected_rows().len(), expected.len());
    for (&actual, expected) in scratch.selected_rows().iter().zip(expected) {
        assert_eq!(actual, expected);
    }
    assert!(output.iter().all(|head| head[0] == 1.0));
}

#[test]
fn f16_attention_matches_explicit_softmax_for_both_kv_heads() {
    let mut state = QsaState::new(2);
    state
        .push(row([0x3c00, 0xc000]), [0.0; INDEX_WIDTH], |_, _| {})
        .unwrap();
    state
        .push(row([0x4200, 0x4000]), [0.0; INDEX_WIDTH], |_, _| {})
        .unwrap();
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    let mut scratch = QsaScratch::default();
    let mut queries = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    for query in &mut queries {
        query[0] = 1.0;
    }
    state
        .attend(
            1,
            &[[0.0; INDEX_WIDTH]; INDEX_HEADS],
            &queries,
            1.0,
            &mut scratch,
            &mut output,
        )
        .unwrap();
    let check = |values: &[[f32; HEAD_WIDTH]; QUERY_HEADS]| {
        let want = [2.761_594_f32, 1.928_055_2];
        for (head, result) in values.iter().enumerate() {
            assert!((result[0] - want[head / 8]).abs() < 1e-6, "head {head}");
            assert!(result[1..].iter().all(|&v| v == 0.0));
        }
    };
    check(&output);
    #[cfg(feature = "ggml-cpu")]
    {
        let ops = crate::quant::CpuOps::new().unwrap();
        state
            .attend_pinned(
                QsaQuery {
                    position: 1,
                    index: &[[0.0; INDEX_WIDTH]; INDEX_HEADS],
                    heads: &queries,
                    scale: 1.0,
                },
                &mut scratch,
                &mut output,
                &ops,
            )
            .unwrap();
        check(&output);
    }
}

#[test]
fn indexer_rectifies_each_head_and_keeps_scratch_bounded_at_large_positions() {
    let position = 65_538;
    let mut state = QsaState::new(position + 2);
    let mut regular = [0; INDEX_WIDTH];
    regular[0] = 0x4000;
    state.pools.resize((position + 1).div_ceil(POOL), regular);
    let winning = 10_000;
    state.pools[winning][0] = 0x4200;
    state.pools[winning][1] = 0xcd00;
    // The next group is still incomplete for this query and cannot contribute.
    state.pools[(position + 1) / POOL][0] = 0x5640;
    let mut queries = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
    queries[0][0] = 1.0;
    queries[1][1] = 1.0;
    let mut scratch = QsaScratch::default();
    let original_capacity = (scratch.top.capacity(), scratch.selected.capacity());
    state
        .select(position, &queries, &mut scratch, scalar_index_dot)
        .unwrap();
    let expected = (0..(TOP_GROUPS - 1) * POOL)
        .chain(winning * POOL..(winning + 1) * POOL)
        .chain((position + 1) / POOL * POOL..=position);
    assert!(scratch.selected_rows().iter().copied().eq(expected));
    assert_eq!(
        (scratch.top.capacity(), scratch.selected.capacity()),
        original_capacity
    );
}

#[cfg(feature = "ggml-cpu")]
#[test]
fn pinned_indexer_uses_the_ggml_reduction_at_the_group_cutoff() {
    let length = (TOP_GROUPS + 1) * POOL;
    let mut state = QsaState::new(length);
    state.rows.resize_with(length, || row([0; KV_HEADS]));
    let mut strong = [0; INDEX_WIDTH];
    strong[0] = 0x3c00;
    state.pools.resize(TOP_GROUPS + 1, strong);
    let mut key_a = [0; INDEX_WIDTH];
    for lane in [2, 60, 83] {
        key_a[lane] = 1; // 2^-24
    }
    key_a[100] = 0xbc00;
    key_a[102] = 0x3c00;
    let mut key_b = [0; INDEX_WIDTH];
    key_b[0] = 2; // 2^-23
    state.pools[TOP_GROUPS - 1] = key_a;
    state.pools[TOP_GROUPS] = key_b;

    let ops = crate::quant::CpuOps::new().unwrap();
    let mut index = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
    index[0].fill(1.0);
    let query = QsaQuery {
        position: length - 1,
        index: &index,
        heads: &[[0.0; HEAD_WIDTH]; QUERY_HEADS],
        scale: 1.0,
    };
    let mut scratch = QsaScratch::default();
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    state
        .attend_pinned(query, &mut scratch, &mut output, &ops)
        .unwrap();
    assert!(!scratch.selected_rows().contains(&((TOP_GROUPS - 1) * POOL)));
    assert!(scratch.selected_rows().contains(&(TOP_GROUPS * POOL)));
}

#[test]
fn the_f16_index_rounds_before_pooling_and_again_before_scoring() {
    let mut state = QsaState::new((TOP_GROUPS + 1) * POOL);
    let mut observed_mean = None;
    for position in 0..(TOP_GROUPS + 1) * POOL {
        let mut raw = [0.0; INDEX_WIDTH];
        raw[0] = [1.000_47, 1.000_47, 1.000_50, 1.0][position % POOL];
        state
            .push(row([0; KV_HEADS]), raw, |first, pool| {
                let group = first / POOL;
                if group == 0 {
                    observed_mean = Some(pool[0]);
                }
                let lanes = match group {
                    511 => [1.000_47, 1.000_47],
                    512 => [1.000_50, 1.0],
                    _ => [2.0, 2.0],
                };
                pool[..2].copy_from_slice(&lanes);
            })
            .unwrap();
    }
    let mut queries = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
    queries[0][..2].fill(1.0);
    let mut scratch = QsaScratch::default();
    state
        .select(
            (TOP_GROUPS + 1) * POOL - 1,
            &queries,
            &mut scratch,
            scalar_index_dot,
        )
        .unwrap();
    assert_eq!(observed_mean, Some(1.0 + 2f32.powi(-12)));
    assert!(!scratch.selected_rows().contains(&(511 * POOL)));
    assert!(scratch.selected_rows().contains(&(512 * POOL)));
}

#[test]
fn every_qsa_budget_boundary_agrees_with_an_explicit_mask_in_prefill_and_decode() {
    fn score(group: usize) -> f32 {
        (group * 17 % 29) as f32 - 14.0
    }
    fn append(state: &mut QsaState, position: usize) {
        let mut key = [0.0; INDEX_WIDTH];
        key[0] = score(position / POOL);
        state.push(row([0; KV_HEADS]), key, |_, _| {}).unwrap();
    }

    let loaded = 2_063;
    let mut prefill = QsaState::new(loaded);
    for position in 0..loaded {
        append(&mut prefill, position);
    }
    let mut queries = [[0.0; INDEX_WIDTH]; INDEX_HEADS];
    queries[0][0] = 1.0;
    let mut decode = QsaState::new(loaded);
    let mut scratch = QsaScratch::default();
    for length in 1..=2_053 {
        append(&mut decode, length - 1);
        if length < 2_047 {
            continue;
        }
        let visible = length / POOL;
        let mut groups: Vec<_> = (0..visible).collect();
        groups.sort_by(|&a, &b| {
            score(b)
                .max(0.0)
                .total_cmp(&score(a).max(0.0))
                .then(a.cmp(&b))
        });
        let mut mask = vec![false; loaded];
        for group in groups.into_iter().take(TOP_GROUPS) {
            mask[group * POOL..(group + 1) * POOL].fill(true);
        }
        mask[visible * POOL..length].fill(true);
        let expected: Vec<_> = mask
            .iter()
            .enumerate()
            .filter_map(|(position, &keep)| keep.then_some(position))
            .collect();
        for state in [&prefill, &decode] {
            state
                .select(length - 1, &queries, &mut scratch, scalar_index_dot)
                .unwrap();
            assert!(
                scratch
                    .selected_rows()
                    .iter()
                    .copied()
                    .eq(expected.iter().copied()),
                "length {length}"
            );
        }
    }
}

#[test]
fn a_failed_pool_append_keeps_the_tail_for_retry() {
    let mut state = QsaState::new(4);
    for token in 0..3 {
        state
            .push(
                row([0; KV_HEADS]),
                [token as f32; INDEX_WIDTH],
                |_, _| unreachable!(),
            )
            .unwrap();
    }
    assert!(
        state
            .push(row([0; KV_HEADS]), [3.0; INDEX_WIDTH], |_, mean| mean[0] =
                f32::NAN)
            .is_err()
    );
    assert!(
        state
            .push(row([0x7c00, 0]), [3.0; INDEX_WIDTH], |_, _| unreachable!())
            .is_err()
    );
    assert!(state.pools.is_empty());
    assert_eq!(state.rows.len(), 3);
    state
        .push(row([0; KV_HEADS]), [3.0; INDEX_WIDTH], |position, mean| {
            assert_eq!(position, 0);
            assert_eq!(*mean, [1.5; INDEX_WIDTH]);
        })
        .unwrap();
    assert_eq!(state.rows.len(), 4);
    assert_eq!(state.pools, [[0x3e00; INDEX_WIDTH]]);
}

#[test]
fn text_rope_rotates_only_the_pinned_split_pairs_at_long_positions() {
    let mut lanes = [0.0f32; 128];
    lanes[0] = 1.0;
    lanes[64] = 3.0;
    lanes[127] = -4.0;
    let position = 1_048_575;
    TextRope::at(position).rotate(&mut lanes).unwrap();
    assert!((lanes[0] - (position as f64).cos() as f32).abs() < 1e-6);
    assert!((lanes[ROPE_LANES / 2] - (position as f64).sin() as f32).abs() < 1e-6);
    assert_eq!(lanes[64], 3.0);
    assert_eq!(lanes[127], -4.0);
    assert!(TextRope::at(position).rotate(&mut lanes[..63]).is_err());
}

#[test]
fn text_rope_matches_pinned_ggml_on_all_rotated_lanes() {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/rope.json")).unwrap();
    let values = |input: &serde_json::Value| {
        input
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect::<Vec<_>>()
    };
    let input = values(&fixture["input"]);
    let mut max_abs = 0.0f32;
    for (position, expected) in fixture["positions"]
        .as_array()
        .unwrap()
        .iter()
        .zip(fixture["rotated_prefix"].as_array().unwrap())
    {
        let position = position.as_u64().unwrap() as usize;
        let mut output = input.clone();
        TextRope::at(position).rotate(&mut output).unwrap();
        for (&actual, expected) in output[..ROPE_LANES].iter().zip(values(expected)) {
            max_abs = max_abs.max((actual - expected).abs());
        }
        assert_eq!(output[ROPE_LANES..], input[ROPE_LANES..]);
    }
    println!("pinned GGML RoPE max absolute error: {max_abs:e}");
    assert!(max_abs < 1e-6);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn f16c_packing_rounds_ties_to_even_and_keeps_subnormal_bits() {
    if !std::is_x86_feature_detected!("f16c") {
        return;
    }
    let mut source = [[0.0; HEAD_WIDTH]; KV_HEADS];
    source[0][..8].copy_from_slice(&[
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        2f32.powi(-24),
        2f32.powi(-25),
        -0.0,
        -65_504.0,
        65_504.0,
        3.0,
    ]);
    let packed = F16Kv::from_f32(&source, &source).unwrap();
    let expected = [0x3c00, 0x3c02, 0x0001, 0, 0x8000, 0xfbff, 0x7bff, 0x4200];
    assert_eq!(packed.key[0][..8], expected);
    assert_eq!(packed.value[0][..8], expected);
    assert!(
        source[0][..8]
            .iter()
            .copied()
            .map(round_half_finite)
            .eq(expected)
    );
    for unsigned in 0..0x7c00_u16 {
        for sign in [0, 0x8000] {
            let bits = unsigned | sign;
            assert_eq!(round_half_finite(half(bits)), bits);
        }
    }
    assert_eq!(half(packed.key[0][2]), source[0][2]);
    assert_eq!(half(packed.key[0][4]).to_bits(), source[0][4].to_bits());
    source[0][0] = 65_520.0;
    assert!(F16Kv::from_f32(&source, &source).is_err());
}

#[cfg(feature = "ggml-cpu")]
#[test]
fn checkpoint_truncates_f16_rows_and_restores_partial_index_tail() {
    for cut in 0..=5 {
        let mut state = QsaState::new(8);
        for position in 0..cut {
            state
                .push(
                    row([position as u16, 0]),
                    [position as f32; INDEX_WIDTH],
                    |_, _| {},
                )
                .unwrap();
        }
        let tail = state.checkpoint_tail();
        for _ in cut..8 {
            state
                .push(row([99, 0]), [99.0; INDEX_WIDTH], |_, _| {})
                .unwrap();
        }
        state.restore_checkpoint(cut, tail);
        assert_eq!(state.rows.len(), cut);
        assert_eq!(state.pools.len(), cut / POOL);
        assert_eq!(state.raw_tail, tail);
        assert!(!state.covers_checkpoint(cut + 1));
        for (position, entry) in state.rows.iter().enumerate() {
            assert_eq!(entry.key[0][0], position as u16);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn index_unpack_matches_all_finite_half_words() {
    if !std::is_x86_feature_detected!("avx") || !std::is_x86_feature_detected!("f16c") {
        return;
    }
    let finite = (0..=u16::MAX)
        .filter(|word| word & 0x7c00 != 0x7c00)
        .collect::<Vec<_>>();
    let (rows, remainder) = finite.as_chunks::<INDEX_WIDTH>();
    assert!(remainder.is_empty());
    for words in rows {
        // SAFETY: the test checked the instruction features above.
        let observed = unsafe { unpack_index_f16c(words) };
        assert_eq!(
            observed.map(f32::to_bits),
            words.map(|word| half(word).to_bits())
        );
    }
}

#[cfg(all(target_arch = "x86_64", feature = "ggml-cpu"))]
#[test]
fn f16_value_update_matches_scalar_fused_rounding() -> io::Result<()> {
    let _ops = crate::quant::CpuOps::new()?;
    let finite = (0..=u16::MAX)
        .filter(|word| word & 0x7c00 != 0x7c00)
        .collect::<Vec<_>>();
    let (rows, remainder) = finite.as_chunks::<HEAD_WIDTH>();
    assert!(remainder.is_empty());
    for words in rows {
        for (reweight, weight) in [(0.0, 1.0), (0.9, 1.0), (1.0, 0.23171), (1.0, 0.0)] {
            let output = std::array::from_fn(|i| (i as f32 - 127.0) * 0.136451);
            let expected =
                std::array::from_fn(|i| half(words[i]).mul_add(weight, output[i] * reweight));
            let mut actual = output;
            // SAFETY: CpuOps initialization checked AVX2, FMA and F16C.
            unsafe { accumulate_f16_fma(&mut actual, words, reweight, weight) };
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
    Ok(())
}
