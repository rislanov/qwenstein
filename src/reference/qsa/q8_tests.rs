use super::*;

#[test]
fn q8_value_update_matches_separately_rounded_dequantization() -> io::Result<()> {
    let _ops = CpuOps::new()?;
    for scale in (0..=u16::MAX).filter(|word| word & 0x7c00 != 0x7c00) {
        let mut packed = [0; HEAD_BYTES];
        for (block_index, block) in packed
            .as_chunks_mut::<BLOCK_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (lane, code) in block[2..].iter_mut().enumerate() {
                *code = (block_index * BLOCK_VALUES + lane) as u8;
            }
        }
        for (previous, weight) in [(0.0, 1.0), (0.9, 0.23171), (1.0, 0.0)] {
            let mut expected = std::array::from_fn(|lane| (lane as f32 - 127.0) * 0.136451);
            let mut actual = expected;
            for (total, value) in expected.iter_mut().zip(decoded(&packed)) {
                *total = value.mul_add(weight, *total * previous);
            }
            // SAFETY: CpuOps initialization checked AVX2, FMA and F16C.
            unsafe { accumulate_q8_fma(&mut actual, &packed, previous, weight) };
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
    Ok(())
}

const ZERO: [[f32; HEAD_WIDTH]; KV_HEADS] = [[0.0; HEAD_WIDTH]; KV_HEADS];
const INDEX: [[f32; INDEX_WIDTH]; INDEX_HEADS] = [[0.0; INDEX_WIDTH]; INDEX_HEADS];

#[test]
fn f16_reset_releases_backing_capacity_and_preserves_limit() {
    let mut state = QsaState::new(POOL + 1);
    for _ in 0..=POOL {
        state
            .push(
                F16Kv::from_f32(&ZERO, &ZERO).unwrap(),
                [7.0; INDEX_WIDTH],
                |_, _| {},
            )
            .unwrap();
    }
    assert!(state.rows.capacity() > 0);
    assert!(state.pools.capacity() > 0);
    state.reset();
    assert!(state.rows.is_empty());
    assert_eq!(state.rows.capacity(), 0);
    assert_eq!(state.pools.capacity(), 0);
    assert_eq!(state.raw_tail, [[0; INDEX_WIDTH]; POOL - 1]);
    assert_eq!(state.limit, POOL + 1);
}

#[test]
fn reset_reuses_all_q8_slabs_and_clears_the_index() {
    let mut state = Q8QsaState::new(SLAB_TOKENS + 1).unwrap();
    let mut key = ZERO;
    key[0][0] = 127.0;
    for _ in 0..=SLAB_TOKENS {
        state
            .push(&key, &ZERO, [7.0; INDEX_WIDTH], |_, _| {})
            .unwrap();
    }
    let allocations: Vec<_> = state
        .slabs
        .iter()
        .map(|slab| (slab.keys.as_ptr(), slab.values.as_ptr()))
        .collect();
    let pool_capacity = state.pools.capacity();
    assert_eq!(allocations.len(), 2);
    state.reset();
    assert!(state.is_empty());
    assert!(state.pools.is_empty());
    assert_eq!(state.pools.capacity(), pool_capacity);
    assert_eq!(state.raw_tail, [[0; INDEX_WIDTH]; POOL - 1]);
    assert!(state.select(0, &INDEX, &mut QsaScratch::default()).is_err());
    for _ in 0..=SLAB_TOKENS {
        state
            .push_with(
                &ZERO,
                &key,
                [0.0; INDEX_WIDTH],
                |_, _| {},
                |_| panic!("reset cache must reuse its existing slabs"),
            )
            .unwrap();
    }
    assert!(
        state
            .slabs
            .iter()
            .map(|slab| (slab.keys.as_ptr(), slab.values.as_ptr()))
            .eq(allocations)
    );
    for token in [0, SLAB_TOKENS] {
        let (key, value) = state.stored(token);
        assert!(key.as_flattened().iter().all(|&byte| byte == 0));
        assert_eq!(&value[0][..3], &[0, 60, 127]);
    }
}

#[test]
fn q8_words_keep_ties_even_and_store_kv_separately() {
    let mut state = Q8QsaState::new(1).unwrap();
    assert!(state.is_empty());
    let mut keys = ZERO;
    keys[0][..5].copy_from_slice(&[127.0, 0.5, -0.5, 1.5, -1.5]);
    keys[1][0] = 63.5;
    let mut values = ZERO;
    values[1][0] = -127.0;
    state
        .push(&keys, &values, [0.0; INDEX_WIDTH], |_, _| {})
        .unwrap();
    assert_eq!(state.len(), 1);
    let (key, value) = state.stored(0);
    assert_eq!(&key[0][..7], &[0, 60, 127, 0, 0, 2, 254]);
    assert_eq!(&key[1][..3], &[0, 56, 127]);
    assert_eq!(&value[1][..3], &[0, 60, 129]);
    assert!(value[0].iter().all(|&byte| byte == 0));
    assert_eq!(
        std::mem::size_of_val(key) + std::mem::size_of_val(value),
        1088
    );
    let mut scratch = QsaScratch::default();
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    state
        .attend(
            0,
            &INDEX,
            &[[0.0; HEAD_WIDTH]; QUERY_HEADS],
            1.0,
            &mut scratch,
            &mut output,
        )
        .unwrap();
    for (head, output) in output.iter().enumerate() {
        let first = if head < QUERY_HEADS / KV_HEADS {
            0.0
        } else {
            -127.0
        };
        assert_eq!(output[0], first);
        assert!(output[1..].iter().all(|&value| value == 0.0));
    }
    assert_eq!(Q8_KV_BYTES_PER_TOKEN_LAYER * 10, 10_880);
    assert!(
        state
            .push(&ZERO, &ZERO, [0.0; INDEX_WIDTH], |_, _| {})
            .is_err()
    );
}

#[test]
fn rejected_rows_do_not_advance_slab_or_index_state() {
    let mut state = Q8QsaState::new(SLAB_TOKENS + 1).unwrap();
    for token in 0..SLAB_TOKENS {
        state
            .push(&ZERO, &ZERO, [token as f32; INDEX_WIDTH], |_, _| {})
            .unwrap();
    }
    let raw_before = state.raw_tail;
    let pools_before = state.pools.len();
    let error = state
        .push_with(
            &ZERO,
            &ZERO,
            [500.0; INDEX_WIDTH],
            |_, _| unreachable!(),
            |_| {
                Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "test slab allocation failure",
                ))
            },
        )
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
    assert_eq!(state.len(), SLAB_TOKENS);
    assert_eq!(state.raw_tail, raw_before);
    assert_eq!(state.pools.len(), pools_before);
    state
        .push(&ZERO, &ZERO, [500.0; INDEX_WIDTH], |_, _| unreachable!())
        .unwrap();
    assert_eq!(state.len(), SLAB_TOKENS + 1);
    assert_eq!(state.raw_tail[0], [round_half_finite(500.0); INDEX_WIDTH]);

    let mut state = Q8QsaState::new(4).unwrap();
    for token in 0..3 {
        state
            .push(
                &ZERO,
                &ZERO,
                [token as f32; INDEX_WIDTH],
                |_, _| unreachable!(),
            )
            .unwrap();
    }
    let invalid_value = [[f32::NAN; HEAD_WIDTH]; KV_HEADS];
    assert!(
        state
            .push(
                &ZERO,
                &invalid_value,
                [3.0; INDEX_WIDTH],
                |_, _| unreachable!()
            )
            .is_err()
    );
    assert!(
        state
            .push(&ZERO, &ZERO, [3.0; INDEX_WIDTH], |_, mean| mean[0] =
                f32::NAN)
            .is_err()
    );
    assert!(state.pools.is_empty());
    assert_eq!(state.len(), 3);
    state
        .push(&ZERO, &ZERO, [3.0; INDEX_WIDTH], |at, mean| {
            assert_eq!(at, 0);
            assert_eq!(*mean, [1.5; INDEX_WIDTH]);
        })
        .unwrap();
    assert_eq!(state.pools, [[round_half_finite(1.5); INDEX_WIDTH]]);
}

#[test]
fn q8_selector_has_the_same_cutoff_and_tail_as_the_pinned_f16_selector() {
    let end = TOP_GROUPS * POOL + 7;
    let mut q8 = Q8QsaState::new(end + 1).unwrap();
    let mut f16 = QsaState::new(end + 1);
    for token in 0..=end {
        let mut index = [0.0; INDEX_WIDTH];
        index[0] = if token / POOL == TOP_GROUPS { 6.0 } else { 1.0 };
        q8.push(&ZERO, &ZERO, index, |_, _| {}).unwrap();
        f16.push(F16Kv::from_f32(&ZERO, &ZERO).unwrap(), index, |_, _| {})
            .unwrap();
    }
    let ops = crate::quant::CpuOps::new().unwrap();
    let mut index = INDEX;
    index[0][0] = 1.0;
    let mut old = QsaScratch::default();
    let mut new = QsaScratch::default();
    let capacity = (new.selected.capacity(), new.top.capacity());
    for position in TOP_GROUPS * POOL - 2..end {
        f16.select(position, &index, &mut old, |q, k| ops.dot_f32(q, k))
            .unwrap();
        q8.select(position, &index, &mut new).unwrap();
        assert!(
            new.selected_rows() == old.selected_rows(),
            "position {position}"
        );
        assert_eq!(new.selected_rows().last().copied(), Some(position));
        assert!(new.selected_rows().windows(2).all(|pair| pair[0] < pair[1]));
    }
    assert!(!new.selected_rows().contains(&((TOP_GROUPS - 1) * POOL)));
    assert_eq!((new.selected.capacity(), new.top.capacity()), capacity);
}

#[test]
fn frozen_rows_match_chronological_gqa_from_a_shared_cache_view() -> io::Result<()> {
    let cutoff = (TOP_GROUPS + 1) * POOL;
    let mut cache = Q8QsaState::new(cutoff + 2)?;
    let mut index = INDEX;
    index[0][0] = 1.0;
    let heads = std::array::from_fn(|head| {
        std::array::from_fn(|lane| ((head * 7 + lane * 5) % 17) as f32 - 8.0)
    });
    let mut scratch = QsaScratch::default();
    let mut frozen = Vec::new();
    for position in 0..cutoff + 2 {
        let mut key = ZERO;
        let mut value = ZERO;
        key[position % KV_HEADS][position % HEAD_WIDTH] = (position % 13) as f32;
        value[position % KV_HEADS][position % HEAD_WIDTH] = (position % 19) as f32 - 9.0;
        cache.push(&key, &value, [position as f32; INDEX_WIDTH], |_, _| {})?;
        if position >= cutoff - 2 {
            let mut expected = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
            cache.select_pinned(position, &index, &mut scratch)?;
            cache.attend_selected_gqa(
                QsaQuery {
                    position,
                    index: &index,
                    heads: &heads,
                    scale: 0.0625,
                },
                scratch.selected_rows(),
                &mut expected,
            )?;
            frozen.push((position, scratch.selected_rows().to_vec(), expected));
        }
    }
    assert!(frozen[0].1.contains(&0));
    assert!(!frozen[1].1.contains(&0));
    let view = cache.gqa_view();
    std::thread::scope(|scope| {
        for (position, rows, expected) in &frozen {
            let view = &view;
            let heads = &heads;
            scope.spawn(move || {
                assert_eq!(rows.last(), Some(position));
                let mut actual = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
                view.attend(heads, *position, rows, 0.0625, &mut actual)
                    .unwrap();
                assert_eq!(
                    actual.map(|row| row.map(f32::to_bits)),
                    expected.map(|row| row.map(f32::to_bits))
                );
            });
        }
    });
    Ok(())
}

#[test]
fn invalid_query_keeps_the_output_unchanged() {
    let mut state = Q8QsaState::new(1).unwrap();
    state
        .push(&ZERO, &ZERO, [0.0; INDEX_WIDTH], |_, _| {})
        .unwrap();
    let mut query = [[1.0; HEAD_WIDTH]; QUERY_HEADS];
    query[QUERY_HEADS - 1][0] = f32::NAN;
    let mut scratch = QsaScratch::default();
    let mut output = [[10.0; HEAD_WIDTH]; QUERY_HEADS];
    assert!(
        state
            .attend(0, &INDEX, &query, 1.0, &mut scratch, &mut output)
            .is_err()
    );
    assert!(output.iter().flatten().all(|&value| value == 10.0));
    assert_eq!(state.len(), 1);
}

#[test]
#[ignore = "requires the M12 native SET_ROWS and FP64 attention fixture"]
fn real_rows_and_writer_edges_match_the_independent_q8_oracle() {
    check_real_rows::<false>();
}

#[test]
#[ignore = "requires the M12 effective packed Q8 query and FP64 attention fixture"]
fn packed_queries_match_independent_effective_q8_attention() {
    check_real_rows::<true>();
}

fn check_real_rows<const PACK_QUERY: bool>() {
    use std::{env, fs, path::PathBuf};

    const TOKENS: usize = 32;
    let folder =
        PathBuf::from(env::var_os("QWENSTEIN_M12_ORACLE").expect("set QWENSTEIN_M12_ORACLE"));
    let read = |name: &str| {
        let path = folder.join(name);
        fs::read(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
    };
    let f32s = |name: &str| {
        let bytes = read(name);
        assert!(bytes.len().is_multiple_of(4), "{name}");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect::<Vec<_>>()
    };
    let f64s = |name: &str| {
        let bytes = read(name);
        assert!(bytes.len().is_multiple_of(8), "{name}");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&chunk| f64::from_le_bytes(chunk))
            .collect::<Vec<_>>()
    };
    fn token<const HEADS: usize>(flat: &[f32], position: usize) -> &[[f32; HEAD_WIDTH]; HEADS] {
        let width = HEAD_WIDTH * HEADS;
        flat[position * width..(position + 1) * width]
            .as_chunks::<HEAD_WIDTH>()
            .0
            .try_into()
            .unwrap()
    }

    let q = f32s("Qcur-3.f32");
    let k = f32s("Kcur-3.f32");
    let v = f32s("Vcur-3.f32");
    let stored_k = read("key.q8_0");
    let stored_v = read("value.q8_0");
    assert_eq!(q.len(), TOKENS * QUERY_HEADS * HEAD_WIDTH);
    assert_eq!(k.len(), TOKENS * KV_HEADS * HEAD_WIDTH);
    assert_eq!(v.len(), k.len());
    assert_eq!(stored_k.len(), TOKENS * KV_HEADS * HEAD_BYTES);
    assert_eq!(stored_v.len(), stored_k.len());
    let mut state = Q8QsaState::new(TOKENS).unwrap();
    for at in 0..TOKENS {
        state
            .push(token(&k, at), token(&v, at), [0.0; INDEX_WIDTH], |_, _| {})
            .unwrap();
        let (actual_k, actual_v) = state.stored(at);
        let span = at * KV_HEADS * HEAD_BYTES..(at + 1) * KV_HEADS * HEAD_BYTES;
        assert!(
            actual_k.as_flattened() == &stored_k[span.clone()],
            "K position {at}"
        );
        assert!(
            actual_v.as_flattened() == &stored_v[span],
            "V position {at}"
        );
    }
    if PACK_QUERY {
        let expected_queries = read("query.q8_0");
        assert_eq!(expected_queries.len(), TOKENS * QUERY_HEADS * HEAD_BYTES);
        let mut scratch = [0u32; HEAD_BYTES / size_of::<u32>()];
        for (index, query) in q.as_chunks::<HEAD_WIDTH>().0.iter().enumerate() {
            let expected = &expected_queries[index * HEAD_BYTES..(index + 1) * HEAD_BYTES];
            assert_eq!(
                state
                    .encoder
                    .encode(query, &mut scratch)
                    .unwrap()
                    .as_bytes(),
                expected,
                "query position {} head {}",
                index / QUERY_HEADS,
                index % QUERY_HEADS
            );
        }
    }
    assert_eq!(state.pools.len(), TOKENS / POOL);
    assert_eq!(state.pools.len() * size_of::<[u16; INDEX_WIDTH]>(), 2048);
    let mut edges = Q8QsaState::new(1).unwrap();
    let raw = f32s("edges.f32");
    let edge = token(&raw, 0);
    let expected = read("edges.q8_0");
    edges
        .push(edge, edge, [0.0; INDEX_WIDTH], |_, _| {})
        .unwrap();
    let (key, value) = edges.stored(0);
    assert_eq!(key.as_flattened(), expected.as_slice());
    assert_eq!(key, value);

    let width = QUERY_HEADS * HEAD_WIDTH;
    let scale = 0.0625;
    let mut scratch = QsaScratch::default();
    let mut output = [[0.0; HEAD_WIDTH]; QUERY_HEADS];
    let query_basis = if PACK_QUERY {
        "q8_native_query"
    } else {
        "q8_from_f32"
    };
    for case in ["complete_causal_prefix", "explicit_subset_and_live_tail"] {
        let expected_q8 = f64s(&format!("{case}-{query_basis}.f64"));
        let expected_f16 = f64s(&format!("{case}-f16.f64"));
        assert_eq!(expected_q8.len(), TOKENS * width);
        assert_eq!(expected_f16.len(), expected_q8.len());
        let mut q8_error = Stats::default();
        let mut f16_difference = Stats::default();
        for at in 0..TOKENS {
            let heads = token(&q, at);
            let query = QsaQuery {
                position: at,
                index: &INDEX,
                heads,
                scale,
            };
            if case == "complete_causal_prefix" {
                if PACK_QUERY {
                    state
                        .attend(at, &INDEX, heads, scale, &mut scratch, &mut output)
                        .unwrap();
                } else {
                    state.select(at, &INDEX, &mut scratch).unwrap();
                    state
                        .attend_selected::<false>(query, scratch.selected_rows(), &mut output)
                        .unwrap();
                }
                assert!(scratch.selected_rows().iter().copied().eq(0..=at));
            } else {
                let visible: Vec<_> = (0..at).step_by(4).chain([at]).collect();
                state
                    .attend_selected::<PACK_QUERY>(query, &visible, &mut output)
                    .unwrap();
            }
            let span = at * width..(at + 1) * width;
            q8_error.observe(output.as_flattened(), &expected_q8[span.clone()]);
            f16_difference.observe(output.as_flattened(), &expected_f16[span]);
        }
        eprintln!(
            "{case} {query_basis} candidate_vs_effective_q8 max_abs={} nrms={}",
            q8_error.max,
            q8_error.nrms()
        );
        eprintln!(
            "{case} candidate_vs_f16 max_abs={} nrms={}",
            f16_difference.max,
            f16_difference.nrms()
        );
        assert!(
            q8_error.max <= (1.0 + q8_error.peak) * 2.0e-5 && q8_error.nrms() <= 2.0e-5,
            "{case}"
        );
    }
}

#[derive(Default)]
struct Stats {
    max: f64,
    peak: f64,
    sse: f64,
    ref_ss: f64,
}

impl Stats {
    fn observe(&mut self, actual: &[f32], reference: &[f64]) {
        for (&value, &expected) in actual.iter().zip(reference) {
            let difference = f64::from(value) - expected;
            assert!(difference.is_finite());
            self.max = self.max.max(difference.abs());
            self.peak = self.peak.max(expected.abs());
            self.sse += difference * difference;
            self.ref_ss += expected * expected;
        }
    }

    fn nrms(&self) -> f64 {
        (self.sse / self.ref_ss.max(1.0e-30)).sqrt()
    }
}

#[test]
fn checkpoint_truncates_every_q8_slab_and_replays_across_boundaries() {
    fn append(state: &mut Q8QsaState, position: usize, branch: f32) {
        let mut key = ZERO;
        key[0][0] = position as f32 + branch;
        let mut value = ZERO;
        value[1][HEAD_WIDTH - 1] = branch - position as f32;
        state
            .push(&key, &value, [branch; INDEX_WIDTH], |_, _| {})
            .unwrap();
    }
    for cut in [0, 1, 2, 3, 4, 5, 255, 256, 257] {
        let mut restored = Q8QsaState::new(260).unwrap();
        let mut fresh = Q8QsaState::new(260).unwrap();
        for position in 0..cut {
            append(&mut restored, position, 1.0);
            append(&mut fresh, position, 1.0);
        }
        let tail = restored.checkpoint_tail();
        for position in cut..260 {
            append(&mut restored, position, 2.0);
        }
        assert!(restored.covers_checkpoint(cut));
        restored.restore_checkpoint(cut, tail);
        assert_eq!(restored.len(), cut);
        assert_eq!(restored.pools, fresh.pools);
        assert_eq!(restored.raw_tail, fresh.raw_tail);
        assert!(!restored.covers_checkpoint(cut + 1));
        for (index, slab) in restored.slabs.iter().enumerate() {
            let expected = cut.saturating_sub(index * SLAB_TOKENS).min(SLAB_TOKENS);
            assert_eq!((slab.keys.len(), slab.values.len()), (expected, expected));
        }
        for position in cut..260 {
            append(&mut restored, position, 3.0);
            append(&mut fresh, position, 3.0);
        }
        for position in 0..260 {
            assert_eq!(restored.stored(position), fresh.stored(position));
        }
        assert_eq!(restored.pools, fresh.pools);
        assert_eq!(restored.raw_tail, fresh.raw_tail);
    }
}

const LAST: usize = 2286;
const SCALE: f32 = 0.0625;

fn check_bits(
    position: usize,
    baseline: &[[f32; HEAD_WIDTH]; QUERY_HEADS],
    grouped: &[[f32; HEAD_WIDTH]; QUERY_HEADS],
) {
    for (lane, (&a, &b)) in baseline
        .iter()
        .flatten()
        .zip(grouped.iter().flatten())
        .enumerate()
    {
        assert!(a.is_finite());
        assert_eq!(a.to_bits(), b.to_bits(), "position {position}, lane {lane}");
    }
}

#[test]
fn grouped_values_match_q8_attention_bits_and_preserve_output_on_error() -> io::Result<()> {
    let mut state = Q8QsaState::new(LAST + 1)?;
    for position in 0..=LAST {
        let key = std::array::from_fn(|kv| {
            std::array::from_fn(|lane| {
                (((position + 1) * (lane + 13 + kv * 5)) % 79) as f32 * 0.125 - 4.0
            })
        });
        let value = std::array::from_fn(|kv| {
            std::array::from_fn(|lane| {
                (((position + 9) * (3 + lane + kv * 11)) % 113) as f32 * 0.0625 - 3.0
            })
        });
        let mut index_key = [0.0; INDEX_WIDTH];
        index_key[0] = if position / POOL == TOP_GROUPS {
            7.0
        } else {
            1.0
        };
        state.push(&key, &value, index_key, |_, _| {})?;
    }
    let mut index = INDEX;
    index[0][0] = 1.0;
    let heads = std::array::from_fn(|head| {
        std::array::from_fn(|lane| (((head + 1) * (lane + 17)) % 67) as f32 * 0.125 - 3.0)
    });
    let mut scratch = QsaScratch::default();
    let mut baseline = [[f32::NAN; HEAD_WIDTH]; QUERY_HEADS];
    let mut grouped = baseline;
    for position in [0, 255, 256, 2047, 2048, 2050, 2051, 2052, 2055, LAST] {
        let query = || QsaQuery {
            position,
            index: &index,
            heads: &heads,
            scale: SCALE,
        };
        state.select(position, &index, &mut scratch)?;
        let selected = scratch.selected_rows();
        let visible = position + 1;
        if visible / POOL <= TOP_GROUPS {
            assert!(selected.iter().copied().eq(0..visible));
        } else {
            let favored = TOP_GROUPS * POOL;
            let tail = visible - visible % POOL;
            let expected = (0..favored - POOL)
                .chain(favored..favored + POOL)
                .chain(tail..visible);
            assert!(selected.iter().copied().eq(expected));
        }
        state.attend_selected::<true>(query(), selected, &mut baseline)?;
        state.attend_selected_gqa(query(), selected, &mut grouped)?;
        check_bits(position, &baseline, &grouped);
    }

    let previous = grouped;
    let mut invalid_heads = heads;
    invalid_heads[QUERY_HEADS - 1][0] = f32::NAN;
    let invalid_query = QsaQuery {
        position: LAST,
        index: &index,
        heads: &invalid_heads,
        scale: SCALE,
    };
    assert!(
        state
            .attend_selected_gqa(invalid_query, scratch.selected_rows(), &mut grouped)
            .is_err()
    );
    check_bits(LAST, &previous, &grouped);
    Ok(())
}
