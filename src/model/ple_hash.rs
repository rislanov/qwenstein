use crate::embedding::{VOCAB, invalid};
use std::io;

pub const PLE_EOS: u32 = 248_044;
pub const PLE_HEADS: usize = 16;
// Values from the metadata of the two shards accepted by Model::open.
const MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
pub(crate) const OFFSETS: [u32; PLE_HEADS] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];
pub(crate) const VOCAB_SIZES: [u32; PLE_HEADS] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// Predecessors run newest first. After a missing or EOS predecessor, all
/// older predecessors read as EOS. The current token always hashes normally.
pub fn row_ids(token: u32, previous: [Option<u32>; 2]) -> io::Result<[u32; PLE_HEADS]> {
    if std::iter::once(token)
        .chain(previous.into_iter().flatten())
        .any(|id| id as usize >= VOCAB)
    {
        return Err(invalid("PLE token is outside the pinned vocabulary"));
    }
    let prior = previous[0].unwrap_or(PLE_EOS);
    let older = if prior == PLE_EOS {
        PLE_EOS
    } else {
        previous[1].unwrap_or(PLE_EOS)
    };
    let two = u64::from(token).wrapping_mul(MULTIPLIERS[0])
        ^ u64::from(prior).wrapping_mul(MULTIPLIERS[1]);
    let three = two ^ u64::from(older).wrapping_mul(MULTIPLIERS[2]);
    Ok(std::array::from_fn(|head| {
        let mixed = if head < 8 { two } else { three };
        OFFSETS[head] + (mixed % u64::from(VOCAB_SIZES[head])) as u32
    }))
}

#[test]
fn row_ids_cover_both_ngram_orders_and_eos_boundaries() {
    let vectors = [
        (
            42,
            [None, None],
            [
                5998820, 14601799, 24612208, 37333136, 42379258, 50490979, 65956499, 74891934,
                89619142, 92046996, 108749534, 110789850, 124470921, 136329843, 141801273,
                152159428,
            ],
        ),
        (
            PLE_EOS,
            [Some(17), Some(42)],
            [
                4407756, 11010748, 20187804, 31521130, 40954626, 59910454, 64677099, 75954496,
                88615313, 97083624, 107886055, 113286160, 127071052, 134884265, 142900457,
                155836707,
            ],
        ),
        (
            1737,
            [Some(PLE_EOS), Some(17)],
            [
                2850552, 11592766, 22292733, 30768468, 41773260, 51670760, 62400859, 79684455,
                84959512, 93395828, 107986170, 115943544, 124144803, 139097081, 142040301,
                156277387,
            ],
        ),
        (
            114000,
            [Some(1737), Some(PLE_EOS)],
            [
                9121209, 14823133, 28283227, 34070264, 47593300, 59079694, 62877780, 70437245,
                83147285, 92423075, 109631798, 111828460, 126449130, 137800386, 142420952,
                154945863,
            ],
        ),
    ];
    for (token, history, expected) in vectors {
        assert_eq!(row_ids(token, history).unwrap(), expected);
    }
    assert!(row_ids(248320, [None, None]).is_err());
}
