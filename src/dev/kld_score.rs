use super::{invalid, read_u32};
use crate::embedding::VOCAB;
use std::io;

const TOP: usize = 256;
const WEIGHTS: usize = TOP + 1;
const RANK: usize = 5;

pub(super) const fn row_bytes() -> usize {
    size_of::<f32>() + TOP * (size_of::<u32>() + size_of::<u16>())
}

#[derive(Clone, Copy)]
pub(super) struct Measure {
    pub kld: f64,
    pub top1: bool,
    pub top5: u8,
    pub margin: f64,
}

pub(super) struct Scorer {
    selected: Vec<bool>,
}

impl Scorer {
    pub(super) fn new() -> io::Result<Self> {
        if !(std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c")) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "KLD requires the pinned x86 F16C format",
            ));
        }
        Ok(Self {
            selected: vec![false; VOCAB],
        })
    }

    pub(super) fn reference_margin(&self, reference: &[u8; row_bytes()]) -> io::Result<f64> {
        let top = 4 + 4 * TOP;
        let weight = |offset| {
            let bits = u16::from_le_bytes(reference[offset..offset + 2].try_into().unwrap());
            f64::from(unsafe { decode_half(bits) })
        };
        let margin = weight(top) - weight(top + 2);
        if !margin.is_finite() || margin < 0.0 {
            return Err(invalid("invalid reference margin"));
        }
        Ok(margin)
    }

    pub(super) fn compare(
        &mut self,
        reference: &[u8; row_bytes()],
        logits: &[f32],
    ) -> io::Result<Measure> {
        if logits.len() != VOCAB {
            return Err(invalid("wrong candidate vocabulary length"));
        }
        let mut ref_weight = [0.0f64; WEIGHTS];
        ref_weight[TOP] = f64::from(f32::from_bits(read_u32(&reference[..4])));
        self.selected.fill(false);
        let id_bytes = &reference[4..4 + 4 * TOP];
        let half_bytes = &reference[4 + 4 * TOP..];
        let mut ids = [0usize; TOP];
        let mut candidates = [0.0f32; TOP];
        let mut encoded = [0u16; TOP];
        let mut peak = f64::NEG_INFINITY;
        for i in 0..TOP {
            let id = read_u32(&id_bytes[4 * i..4 * i + 4]) as usize;
            let selected = self
                .selected
                .get_mut(id)
                .ok_or_else(|| invalid("invalid reference token ID"))?;
            if std::mem::replace(selected, true) {
                return Err(invalid("duplicate reference token ID"));
            }
            ids[i] = id;
            candidates[i] = logits[id];
            peak = peak.max(f64::from(logits[id]));
            encoded[i] = u16::from_le_bytes(half_bytes[2 * i..2 * i + 2].try_into().unwrap());
        }
        let mut top5 = [usize::MAX; RANK];
        let mut tail_peak = f64::NEG_INFINITY;
        for (id, &logit) in logits.iter().enumerate() {
            if !logit.is_finite() {
                return Err(invalid("non-finite candidate logit"));
            }
            if !self.selected[id] {
                tail_peak = tail_peak.max(f64::from(logit));
            }
            if top5[RANK - 1] == usize::MAX || logit > logits[top5[RANK - 1]] {
                let rank = top5
                    .iter()
                    .position(|&i| i == usize::MAX || logit > logits[i])
                    .unwrap();
                top5.copy_within(rank..RANK - 1, rank + 1);
                top5[rank] = id;
            }
        }
        let mut tail_mass = 0.0;
        for (&value, &selected) in logits.iter().zip(&self.selected) {
            if !selected {
                tail_mass += (f64::from(value) - tail_peak).exp();
            }
        }
        let mut candidate_weight = [0.0; WEIGHTS];
        // Round the candidate and the reference over the same support, each
        // relative to its own peak. The complement is accumulated directly.
        for (i, value) in candidates.iter_mut().enumerate() {
            *value = (f64::from(*value) - peak) as f32;
            ref_weight[i] = f64::from(unsafe { decode_half(encoded[i]) });
            candidate_weight[i] = f64::from(unsafe { canonicalize(*value) });
        }
        candidate_weight[TOP] = f64::from((tail_peak - peak + tail_mass.ln()) as f32);
        let kld = divergence(&ref_weight, &candidate_weight)?;
        let margin = self.reference_margin(reference)?;
        Ok(Measure {
            kld,
            top1: top5[0] == ids[0],
            top5: ids[..RANK].iter().filter(|id| top5.contains(id)).count() as u8,
            margin,
        })
    }
}

#[target_feature(enable = "avx,f16c")]
unsafe fn canonicalize(value: f32) -> f32 {
    use std::arch::x86_64::*;
    let rounded = _mm256_cvtps_ph::<0>(_mm256_set1_ps(value));
    _mm_cvtss_f32(_mm256_castps256_ps128(_mm256_cvtph_ps(rounded)))
}

#[target_feature(enable = "avx,f16c")]
unsafe fn decode_half(bits: u16) -> f32 {
    use std::arch::x86_64::*;
    let value = _mm256_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits)));
    _mm_cvtss_f32(_mm256_castps256_ps128(value))
}

fn divergence(reference: &[f64; WEIGHTS], candidate: &[f64; WEIGHTS]) -> io::Result<f64> {
    if reference
        .iter()
        .chain(candidate)
        .any(|value| !value.is_finite())
    {
        return Err(invalid("non-finite grouped log weight"));
    }
    let log_mass = |weights: &[f64]| {
        let max = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        max + weights.iter().map(|&x| (x - max).exp()).sum::<f64>().ln()
    };
    let ref_mass = log_mass(reference);
    let test_mass = log_mass(candidate);
    let kld = reference
        .iter()
        .zip(candidate)
        .map(|(&p, &q)| {
            let p = p - ref_mass;
            p.exp() * (p - (q - test_mass))
        })
        .sum::<f64>();
    if !kld.is_finite() || kld < -1e-12 {
        return Err(invalid("invalid grouped KLD"));
    }
    Ok(kld.max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkl2_exact_self_shift_and_changed_tail() {
        let mut scorer = Scorer::new().unwrap();
        let mut logits = vec![0.0; VOCAB];
        logits[0] = 32.0;
        let mut row = [0; row_bytes()];
        let tail = ((VOCAB - TOP) as f64).ln() - 32.0;
        row[..4].copy_from_slice(&(tail as f32).to_le_bytes());
        for i in 0..TOP {
            row[4 + i * 4..8 + i * 4].copy_from_slice(&(i as u32).to_le_bytes());
            let bits = if i == 0 { 0u16 } else { 0xd000u16 };
            row[4 + TOP * 4 + i * 2..6 + TOP * 4 + i * 2].copy_from_slice(&bits.to_le_bytes());
        }
        let base = scorer.compare(&row, &logits).unwrap();
        assert_eq!(base.kld, 0.0);
        assert!(base.top1);
        assert_eq!(base.top5, 5);
        assert_eq!(base.margin, 32.0);
        for score in &mut logits {
            *score += 1.0 / 64.0;
        }
        assert_eq!(scorer.compare(&row, &logits).unwrap().kld, 0.0);
        logits[1000] = logits[0];
        let moved = scorer.compare(&row, &logits).unwrap();
        assert!(moved.top1);
        assert_eq!(moved.top5, 4);
        assert_eq!(moved.margin, base.margin);
        assert!((moved.kld - std::f64::consts::LN_2).abs() < 1e-6);
    }
}
