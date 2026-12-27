use super::RowKernel;
use crate::gguf::GgmlType::*;

#[test]
fn vector_math_handles_in_place_tails_and_invalid_inputs() {
    let input = [-3.0_f32, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, -0.5];
    let mut silu = input;
    super::silu_in_place(&mut silu).unwrap();
    for (actual, value) in silu.iter().zip(input) {
        assert!((actual - value / (1.0 + (-value).exp())).abs() < 1e-6);
    }
    let gates = [0.5_f32; 9];
    let mut swiglu = input;
    super::swiglu_in_place(&mut swiglu, &gates).unwrap();
    for (actual, expected) in swiglu.iter().zip(silu) {
        assert!((actual - expected * 0.5).abs() < 1e-6);
    }
    let mut scores = input;
    super::softmax_in_place(&mut scores).unwrap();
    assert!((scores.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(scores.windows(2).any(|pair| pair[0] < pair[1]));
    assert!(super::swiglu_in_place(&mut scores, &gates[..8]).is_err());
    assert!(super::softmax_in_place(&mut []).is_err());
    assert!(super::softmax_in_place(&mut [f32::NAN]).is_err());
}

#[test]
fn cpu_ops_dot_fixed_width_rows() {
    let ops = super::CpuOps::new().unwrap();
    let left = [2.0_f32; 128];
    let right = [0.5_f32; 128];
    assert_eq!(ops.dot_f32(&left, &right), 128.0);
    let half = [0x3c00_u16; 256];
    let full = [0.5_f32; 256];
    assert_eq!(ops.dot_f16_f32(&half, &full), 128.0);
    let mut values = [0.0_f32; 8192];
    values[0] = 1.0;
    ops.silu_in_place(&mut values);
    assert!((values[0] - 1.0 / (1.0 + (-1.0_f32).exp())).abs() < 1e-6);
}

#[repr(align(4))]
struct Block([u8; 210]);

#[test]
fn decodes_source_bits_and_matches_scalar_dot_for_all_model_types() {
    let mut block = Block([0; 210]);
    for kind in [F32, F16, Bf16, Q8_0, Q4K, Q5K, Q6K, Iq4Nl, Iq4Xs] {
        block.0.fill(0);
        let bytes = &mut block.0;
        let expected: Vec<f32> = match kind {
            F32 => {
                bytes[..4].copy_from_slice(&(-1.5f32).to_le_bytes());
                vec![-1.5]
            }
            F16 => {
                bytes[..2].copy_from_slice(&0xbe00u16.to_le_bytes());
                vec![-1.5]
            }
            Bf16 => {
                bytes[..2].copy_from_slice(&0xbfc0u16.to_le_bytes());
                vec![-1.5]
            }
            Q8_0 => {
                bytes[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                for (idx, byte) in bytes[2..34].iter_mut().enumerate() {
                    *byte = if idx % 2 == 0 { 0x80 } else { 0x7f };
                }
                (0..32)
                    .map(|i| if i % 2 == 0 { -64.0 } else { 63.5 })
                    .collect()
            }
            Q4K | Q5K => {
                bytes[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                bytes[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
                bytes[4..16].copy_from_slice(&[2, 2, 2, 2, 1, 1, 1, 1, 0x12, 0x12, 0x12, 0x12]);
                let low_start = if kind == Q5K {
                    bytes[16..48].fill(0xaa);
                    48
                } else {
                    16
                };
                bytes[low_start..low_start + 128].fill(0x21);
                let high = if kind == Q5K { 17.5 } else { 1.5 };
                (0..256)
                    .map(|i| if i % 64 < 32 { 0.5 } else { high })
                    .collect()
            }
            Q6K => {
                bytes[..128].fill(0x10);
                bytes[128..192].fill(0xe4);
                for (idx, scale) in bytes[192..208].iter_mut().enumerate() {
                    *scale = if idx % 2 == 0 { 1 } else { 0xff };
                }
                bytes[208..210].copy_from_slice(&0x3800u16.to_le_bytes());
                (0..256)
                    .map(|i| {
                        let value = [-16.0, -8.0, 0.5, 8.5][i % 128 / 32];
                        if i % 32 < 16 { value } else { -value }
                    })
                    .collect()
            }
            Iq4Nl => {
                bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                bytes[2..18].fill(0xf0);
                (0..32)
                    .map(|i| if i < 16 { -127.0 } else { 113.0 })
                    .collect()
            }
            Iq4Xs => {
                bytes[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                bytes[2..4].copy_from_slice(&0xaaaau16.to_le_bytes());
                bytes[4..8].fill(0x21);
                bytes[8..136].fill(0xf0);
                (0..256)
                    .map(|i| {
                        let value = if i % 32 < 16 { -127.0 } else { 113.0 };
                        if i % 64 < 32 { value } else { 2.0 * value }
                    })
                    .collect()
            }
        };
        let width = expected.len();
        let kernel = RowKernel::new(kind, width).unwrap();
        let stored = &bytes[..kind.block_layout().1 as usize];
        let mut unpacked = vec![f32::NAN; width];
        kernel.decode(stored, &mut unpacked).unwrap();
        assert_eq!(unpacked, expected, "{kind:?} decode");

        // All activation values survive the chosen encoders exactly.
        let mut input: Vec<_> = (0..width)
            .map(|i| ((i * 31 + 1) % 160) as f32 - 80.0)
            .collect();
        input[0] = 127.0;
        let mut storage = vec![0; kernel.activation_words()];
        let activation = kernel.encode(&input, &mut storage).unwrap();
        let reference: f64 = expected
            .iter()
            .zip(&input)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        assert_eq!(
            kernel.dot(stored, &activation).unwrap(),
            reference as f32,
            "{kind:?} dot"
        );
    }
}

#[test]
fn decodes_zero_and_extreme_finite_weight_scales() {
    for kind in [F32, F16, Bf16, Q8_0, Q4K, Q5K, Q6K, Iq4Nl, Iq4Xs] {
        let (width, _) = kind.block_layout();
        let kernel = RowKernel::new(kind, width as usize).unwrap();
        let mut block = Block([0; 210]);
        let stored = &mut block.0[..kernel.row_bytes()];
        let mut output = vec![f32::NAN; width as usize];
        kernel.decode(stored, &mut output).unwrap();
        assert!(output.iter().all(|&v| v == 0.0), "{kind:?} zero block");

        for negative in [false, true] {
            let sign = if negative { -1.0 } else { 1.0 };
            let sign_bit = if negative { 0x8000 } else { 0 };
            for case in 0..2 {
                let half = if case == 0 { 65_504.0 } else { 2f32.powi(-24) } * sign;
                let half_bits = ((if case == 0 { 0x7bffu16 } else { 1 }) | sign_bit).to_le_bytes();
                let expected = match kind {
                    F32 => {
                        let value = if case == 0 {
                            f32::MAX
                        } else {
                            f32::from_bits(1)
                        } * sign;
                        stored.copy_from_slice(&value.to_le_bytes());
                        value
                    }
                    Bf16 => {
                        let bits = (if case == 0 { 0x7f7fu16 } else { 1 }) | sign_bit;
                        stored.copy_from_slice(&bits.to_le_bytes());
                        f32::from_bits(u32::from(bits) << 16)
                    }
                    F16 => {
                        stored.copy_from_slice(&half_bits);
                        half
                    }
                    Q8_0 => {
                        stored[..2].copy_from_slice(&half_bits);
                        stored[2..].fill(0x80);
                        -128.0 * half
                    }
                    Q4K | Q5K => {
                        stored[2..4].copy_from_slice(&half_bits);
                        stored[8..12].fill(1);
                        stored[12..16].fill(0x10);
                        -half
                    }
                    Q6K => {
                        stored[192..208].fill(1);
                        stored[208..210].copy_from_slice(&half_bits);
                        -32.0 * half
                    }
                    Iq4Nl => {
                        stored[..2].copy_from_slice(&half_bits);
                        -127.0 * half
                    }
                    Iq4Xs => {
                        stored[..2].copy_from_slice(&half_bits);
                        stored[2..4].copy_from_slice(&0xaaaau16.to_le_bytes());
                        stored[4..8].fill(0x11);
                        -127.0 * half
                    }
                };
                kernel.decode(stored, &mut output).unwrap();
                assert!(
                    output.iter().all(|&v| v == expected),
                    "{kind:?} with expected value {expected}"
                );
            }
        }
    }
}

#[test]
fn preserves_native_q8_rounding_and_clears_zero_block_sums() {
    let q8 = RowKernel::new(Q8_0, 32).unwrap();
    let mut input = [0.0; 32];
    input[..5].copy_from_slice(&[127.0, 0.5, -0.5, 1.5, -1.5]);
    let mut storage = vec![0; q8.activation_words()];
    let activation = q8.encode(&input, &mut storage).unwrap();
    assert_eq!(&activation.as_bytes()[..7], &[0, 60, 127, 0, 0, 2, 254]);

    let q8k = RowKernel::new(Q4K, 512).unwrap();
    let mut input = [0.0; 512];
    input[..256].fill(127.0);
    let mut storage = vec![u32::MAX; q8k.activation_words()];
    let activation = q8k.encode(&input, &mut storage).unwrap();
    assert_eq!(&activation.as_bytes()[260..262], &(-2032i16).to_le_bytes());
    assert!(activation.as_bytes()[292..].iter().all(|&value| value == 0));
}

#[test]
fn rejects_bad_shapes_and_incompatible_activations_before_native_code() {
    assert!(RowKernel::new(F32, 0).is_err());
    assert!(RowKernel::new(Q4K, 255).is_err());
    let kernel = RowKernel::new(Q8_0, 32).unwrap();
    let block = Block([0; 210]);
    let mut output = [0.0f32; 32];
    assert!(kernel.decode(&block.0[..33], &mut output).is_err());
    assert!(kernel.decode(&block.0[1..35], &mut output).is_err());
    assert!(kernel.decode(&block.0[..34], &mut output[..31]).is_err());

    let mut storage = vec![0; kernel.activation_words()];
    assert!(kernel.encode(&[f32::NAN; 32], &mut storage).is_err());
    assert!(kernel.encode(&[f32::MAX; 32], &mut storage).is_err());
    assert!(
        kernel
            .encode(&[f32::MIN_POSITIVE; 32], &mut storage)
            .is_err()
    );
    assert!(kernel.encode(&[0.0; 32], &mut []).is_err());

    let float = RowKernel::new(F16, 32).unwrap();
    let wrong_layout = float.encode(&[0.0; 32], &mut []).unwrap();
    assert!(kernel.dot(&block.0[..34], &wrong_layout).is_err());
}

#[test]
fn requires_natural_alignment_for_k_blocks_with_paired_half_scales() {
    #[repr(align(4))]
    struct Aligned([u8; 180]);
    let block = Aligned([0; 180]);
    let input = [0.0; 256];
    for kind in [Q4K, Q5K] {
        let kernel = RowKernel::new(kind, 256).unwrap();
        let misaligned = &block.0[2..2 + kernel.row_bytes()];
        assert!(kernel.check_weights(misaligned).is_err());
        assert!(kernel.decode(misaligned, &mut [0.0; 256]).is_err());
        let mut storage = vec![0; kernel.activation_words()];
        let activation = kernel.encode(&input, &mut storage).unwrap();
        assert!(kernel.dot(misaligned, &activation).is_err());
    }
}

#[test]
#[ignore = "requires verified GGUF shards and capture_rows.py output"]
fn pinned_rows_match_gguf_py_and_scalar() {
    use crate::gguf::Model;
    use std::{collections::BTreeSet, env, fs, path::PathBuf};

    let required = |name| env::var_os(name).unwrap_or_else(|| panic!("set {name}"));
    let model = Model::open(required("QWENSTEIN_SHARD_1"), required("QWENSTEIN_SHARD_2")).unwrap();
    // SAFETY: the pinned fixture files are held read-only and are not edited during this run.
    let weights = unsafe { model.map_weights().unwrap() };
    let directory = PathBuf::from(required("QWENSTEIN_ROW_ORACLE"));
    let manifest = fs::read_to_string(directory.join("rows.tsv")).unwrap();
    let mut entries = manifest.lines();
    assert_eq!(entries.next(), Some("name\ttype_id\twidth\trow\toracle"));
    let mut types = BTreeSet::new();

    for entry in entries {
        let cells: Vec<_> = entry.split('\t').collect();
        let [name, kind, width, row_index, oracle] = cells.as_slice() else {
            panic!("invalid fixture row {entry:?}");
        };
        let kind: u32 = kind.parse().unwrap();
        let width: usize = width.parse().unwrap();
        let index: usize = row_index.parse().unwrap();
        let (tensor, data) = weights.get(name).unwrap();
        assert_eq!(tensor.kind as u32, kind, "{name}");
        assert_eq!(tensor.dimensions[0] as usize, width, "{name}");
        types.insert(kind);
        let kernel = RowKernel::new(tensor.kind, width).unwrap();
        let stored = data.chunks_exact(kernel.row_bytes()).nth(index).unwrap();
        let expected = fs::read(directory.join(oracle)).unwrap();
        assert_eq!(expected.len(), width * size_of::<f32>(), "{name}");
        let expected: Vec<_> = expected
            .as_chunks::<{ size_of::<f32>() }>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let mut decoded = vec![0.0; width];
        kernel.decode(stored, &mut decoded).unwrap();
        assert_eq!(decoded, expected, "{name} [{index}] decode");

        // Integer inputs and a max of 127 in each sub-block make every encoded
        // activation exact, isolating dot error from input quantization.
        let input: Vec<_> = (0..width)
            .map(|i| {
                if i % 32 == 0 {
                    127.0
                } else {
                    ((i * 31 + 5) % 160) as f32 - 80.0
                }
            })
            .collect();
        let mut scratch = vec![0; kernel.activation_words()];
        let encoded = kernel.encode(&input, &mut scratch).unwrap();
        let actual = kernel.dot(stored, &encoded).unwrap();
        let (scalar, sum_abs) =
            expected
                .iter()
                .zip(&input)
                .fold((0.0, 0.0), |(sum, abs), (&x, &y)| {
                    let product = f64::from(x) * f64::from(y);
                    (sum + product, abs + product.abs())
                });
        let limit = f64::from(f32::EPSILON) * (width as f64 + 8.0) * sum_abs;
        let error = (f64::from(actual) - scalar).abs();
        assert!(
            actual.is_finite() && error <= limit,
            "{name} [{index}] dot {actual}, expected {scalar}, error {error}, limit {limit}"
        );
        println!("row\t{name}\t{kind}\t{index}\t{width}\t{actual}\t{scalar}\t{error}\t{limit}");
    }
    assert_eq!(types, BTreeSet::from([0, 1, 8, 12, 13, 14, 20, 23, 30]));
}
