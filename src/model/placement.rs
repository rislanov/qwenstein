use super::plan::{BLOCKS, EXPERTS};
use std::{borrow::Cow, fs, io, path::Path};

pub(super) const CONTROL_LAYERS: usize = 15;
const DEFAULT_PROFILE: &str = "profiles/default.qprof";
const BUNDLED_PROFILE: &[u8] = include_bytes!("../../profiles/default.qprof");
const SLOT_BYTES: [u64; 3] = [1_835_008, 1_900_544, 2_301_952];

fn default_profile(path: &Path) -> io::Result<Cow<'static, [u8]>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Cow::Owned(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Cow::Borrowed(BUNDLED_PROFILE)),
        Err(error) => Err(error),
    }
}

#[derive(Clone)]
pub(super) struct Placement {
    pub pairs: Vec<(usize, usize)>,
    pub name: String,
    pub host_arena: bool,
    pub spares: [usize; 3],
}

pub(super) struct FittedReference {
    pub slots: Box<[[i32; EXPERTS]; BLOCKS]>,
    pub counts: [u32; 3],
    pub budget: u64,
}

impl Placement {
    pub fn reserve_from_fit(&mut self, budget: u64) -> io::Result<FittedReference> {
        const SPARES: [u32; 3] = [8, 16, 8];
        if self.spares != [0; 3] || self.expert_bytes() > budget {
            return Err(io::Error::other("expected fitted static expert placement"));
        }
        let mut slots = Box::new([[-1; EXPERTS]; BLOCKS]);
        let mut counts = [0u32; 3];
        for &(layer, expert) in &self.pairs {
            let count = &mut counts[pool(layer)];
            slots[layer][expert] = *count as i32;
            *count += 1;
        }
        if counts
            .iter()
            .zip(SPARES)
            .any(|(&count, spares)| count <= spares)
        {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "no fitted expert reserve",
            ));
        }
        // Keep each pool's physical size and the slot ordinals of its prefix.
        self.pairs.retain(|&(layer, expert)| {
            let group = pool(layer);
            slots[layer][expert] < (counts[group] - SPARES[group]) as i32
        });
        self.spares = SPARES.map(|count| count as usize);
        if self.counts().contains(&0) {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "fitted reserve leaves an empty layer",
            ));
        }
        Ok(FittedReference {
            slots,
            counts,
            budget,
        })
    }

    pub fn control() -> Self {
        Self {
            pairs: (0..CONTROL_LAYERS)
                .flat_map(|layer| (0..EXPERTS).map(move |expert| (layer, expert)))
                .collect(),
            name: "reference-layers".into(),
            host_arena: false,
            spares: [0; 3],
        }
    }

    pub fn profile(path: Option<&Path>) -> io::Result<Self> {
        match path {
            Some(path) if path == Path::new("reference-layers") => Ok(Self::control()),
            Some(path) => Self::parse(&fs::read(path)?, path.display().to_string()),
            None => Self::parse(
                &default_profile(Path::new(DEFAULT_PROFILE))?,
                "default.qprof".into(),
            ),
        }
    }

    pub fn default_matches_bundle() -> io::Result<bool> {
        Ok(default_profile(Path::new(DEFAULT_PROFILE))?.as_ref() == BUNDLED_PROFILE)
    }

    pub fn bundled_profile() -> io::Result<Self> {
        Self::parse(BUNDLED_PROFILE, "default.qprof".into())
    }

    // An optional measured ranking can only extend the exact bundled prefix.
    // A missing ranking uses a deterministic round-robin tail, not trained scores.
    pub fn expanded_profile() -> io::Result<Self> {
        let path = Path::new("profiles/expanded-v1.qprof");
        match fs::read(path) {
            Ok(bytes) => Self::expanded_v1(Some(&bytes)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Self::expanded_v1(None),
            Err(e) => Err(e),
        }
    }

    pub fn expanded_v1(data: Option<&[u8]>) -> io::Result<Self> {
        if let Some(bytes) = data {
            let full = Self::parse(bytes, "expanded-v1.qprof".into())?;
            if full.pairs.len() != BLOCKS * EXPERTS
                || !bytes[8..].starts_with(&BUNDLED_PROFILE[8..])
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "expected a full expanded-v1 ranking with the bundled prefix",
                ));
            }
            return Ok(full);
        }
        let mut full = Self::bundled_profile()?;
        full.name = "expanded-v1-round-robin".into();
        let mut present = [[false; EXPERTS]; BLOCKS];
        for &(layer, id) in &full.pairs {
            present[layer][id] = true;
        }
        for id in 0..EXPERTS {
            for (layer, used) in present.iter().enumerate() {
                if !used[id] {
                    full.pairs.push((layer, id));
                }
            }
        }
        Ok(full)
    }

    pub fn ordered_digest(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for &(layer, expert) in &self.pairs {
            hash.update([layer as u8, expert as u8]);
        }
        format!("{:x}", hash.finalize())
    }

    fn parse(data: &[u8], name: String) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid placement profile");
        let [b'Q', b'V', b'2', b'P', a, b, c, d, records @ ..] = data else {
            return Err(invalid());
        };
        let count = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
        if count > BLOCKS * EXPERTS || records.len() != count * 8 {
            return Err(invalid());
        }
        let mut pairs = Vec::with_capacity(count);
        let mut seen = [[false; EXPERTS]; BLOCKS];
        let mut previous = f32::INFINITY;
        for record in records.chunks_exact(8) {
            let layer = usize::from(record[0]);
            let expert = usize::from(u16::from_le_bytes([record[2], record[3]]));
            let score = f32::from_le_bytes(record[4..8].try_into().unwrap());
            if layer >= BLOCKS
                || record[1] != 0
                || expert >= EXPERTS
                || !score.is_finite()
                || score > previous
                || seen[layer][expert]
            {
                return Err(invalid());
            }
            previous = score;
            seen[layer][expert] = true;
            pairs.push((layer, expert));
        }
        Ok(Self {
            pairs,
            name,
            host_arena: true,
            spares: [0; 3],
        })
    }

    pub fn adaptive(mut self) -> Self {
        let mut per_layer = self.counts();
        let reserve = [8, 16, 8];
        self.pairs.reverse();
        self.pairs.retain(|&(layer, _)| {
            let group = pool(layer);
            if self.spares[group] == reserve[group] || per_layer[layer] <= 1 {
                return true;
            }
            per_layer[layer] -= 1;
            self.spares[group] += 1;
            false
        });
        self.pairs.reverse();
        self.host_arena = true;
        self
    }

    pub fn counts(&self) -> [u32; BLOCKS] {
        let mut counts = [0; BLOCKS];
        for &(layer, _) in &self.pairs {
            counts[layer] += 1;
        }
        counts
    }

    pub fn expert_bytes(&self) -> u64 {
        self.spare_bytes()
            + self
                .pairs
                .iter()
                .map(|&(layer, _)| SLOT_BYTES[pool(layer)])
                .sum::<u64>()
    }

    pub fn spare_bytes(&self) -> u64 {
        self.spares
            .into_iter()
            .zip(SLOT_BYTES)
            .map(|(n, bytes)| n as u64 * bytes)
            .sum()
    }

    pub fn fit_expert_budget(&mut self, budget: u64) -> io::Result<()> {
        let mut remaining = budget
            .checked_sub(self.spare_bytes())
            .ok_or_else(|| io::Error::other("adaptive spare slots exceed VRAM budget"))?;
        let mut kept = 0;
        for &(layer, _) in &self.pairs {
            let bytes = SLOT_BYTES[pool(layer)];
            if remaining < bytes {
                break;
            }
            remaining -= bytes;
            kept += 1;
        }
        self.pairs.truncate(kept);
        Ok(())
    }

    /// Static synthetic-depth benchmark only. Return the fitted hit rate and
    /// the fraction lost from the original profile on the same route records.
    pub fn modeled_hits(&self, raw: &[u8], budget: u64) -> io::Result<(f64, f64)> {
        const ROUTES: usize = BLOCKS * 8;
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "invalid held-out routes");
        let [_, _, _, _, a, b, c, d, records @ ..] = raw else {
            return Err(bad());
        };
        if !matches!(&raw[..4], b"QWRT" | b"QV2R") {
            return Err(bad());
        }
        let count = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
        if count == 0
            || records.chunks_exact(1 + ROUTES).len() != count
            || records.len() % (1 + ROUTES) != 0
        {
            return Err(bad());
        }
        let mut fitted = self.clone();
        fitted.fit_expert_budget(budget)?;
        let mut resident = [[false; EXPERTS]; BLOCKS];
        let mut original = [[false; EXPERTS]; BLOCKS];
        for &(layer, expert) in &self.pairs {
            original[layer][expert] = true;
        }
        for &(layer, expert) in &fitted.pairs {
            resident[layer][expert] = true;
        }
        let mut hits = 0usize;
        let mut before = 0usize;
        for record in records.chunks_exact(1 + ROUTES) {
            if record[0] > 1 {
                return Err(bad());
            }
            for (layer, ids) in record[1..].chunks_exact(8).enumerate() {
                for (rank, &id) in ids.iter().enumerate() {
                    if ids[..rank].contains(&id) {
                        return Err(bad());
                    }
                    before += usize::from(original[layer][id as usize]);
                    hits += usize::from(resident[layer][id as usize]);
                }
            }
        }
        let total = (count * ROUTES) as f64;
        let rate = hits as f64 / total;
        Ok((rate, before as f64 / total - rate))
    }
}

pub(super) fn pool(layer: usize) -> usize {
    match layer {
        0..8 => 0,
        8..32 => 1,
        _ => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expanded_v1_complete_order_and_limits() {
        let old = Placement::bundled_profile().unwrap();
        let mut full = Placement::expanded_v1(None).unwrap();
        assert_eq!(old.pairs.len(), 3642);
        assert!(full.pairs.starts_with(&old.pairs));
        assert_eq!(full.pairs.len(), 10240);
        assert_eq!(
            full.pairs
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            10240
        );
        assert_eq!(full.expert_bytes(), 19216 << 20);
        let mut clipped = full.clone();
        clipped.fit_expert_budget(6832 << 20).unwrap();
        assert_eq!(clipped.ordered_digest(), old.ordered_digest());
        let mut data = BUNDLED_PROFILE.to_vec();
        assert!(Placement::expanded_v1(Some(&data)).is_err());
        data[4..8].copy_from_slice(&10240u32.to_le_bytes());
        for &(layer, expert) in &full.pairs[3642..] {
            data.extend([layer as u8, 0, expert as u8, 0, 0, 0, 0, 0]);
        }
        assert_eq!(
            Placement::expanded_v1(Some(&data)).unwrap().pairs,
            full.pairs
        );
        data.swap(8, 16);
        assert!(Placement::expanded_v1(Some(&data)).is_err());
        data.swap(8, 16);
        let last = data.len() - 8;
        data.copy_within(last - 8..last, last);
        assert!(Placement::expanded_v1(Some(&data)).is_err());
        let digest = full.ordered_digest();
        full.pairs.swap(4000, 4001);
        assert_ne!(full.ordered_digest(), digest);
        let reference = full.reserve_from_fit(full.expert_bytes()).unwrap();
        assert_eq!(reference.counts, [2048, 6144, 2048]);
        assert_eq!(full.spares, [8, 16, 8]);
        assert_eq!(full.pairs.len(), 10208);
        for (group, count) in reference.counts.into_iter().enumerate() {
            let mut slots: Vec<_> = reference
                .slots
                .iter()
                .enumerate()
                .filter(|(l, _)| pool(*l) == group)
                .flat_map(|(_, s)| s.iter().copied())
                .collect();
            slots.sort_unstable();
            assert_eq!(slots, (0..count as i32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn default_profile_prefers_disk_and_only_falls_back_when_missing() {
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("qwenstein-profile-{}-{suffix}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let current = dir.join("default.qprof");
        assert_eq!(default_profile(&current).unwrap().as_ref(), BUNDLED_PROFILE);
        assert!(default_profile(&dir).is_err());
        fs::write(&current, b"current").unwrap();
        assert_eq!(default_profile(&current).unwrap().as_ref(), b"current");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fitted_reserve_keeps_reference_slots_inside_the_static_budget() {
        let budget = 5_854_766_848;
        let mut placement = Placement::bundled_profile().unwrap();
        placement.fit_expert_budget(budget).unwrap();
        let used = placement.expert_bytes();
        let initial = placement.pairs.clone();
        let reference = placement.reserve_from_fit(budget).unwrap();
        assert_eq!(reference.counts, [620, 1763, 593]);
        assert_eq!(reference.budget, budget);
        assert_eq!(placement.spares, [8, 16, 8]);
        assert_eq!(placement.expert_bytes(), used);
        assert_eq!(initial.len() - placement.pairs.len(), 32);
        let mut ordinal = [0; 3];
        for (layer, expert) in initial {
            let pool = pool(layer);
            let slot = reference.slots[layer][expert];
            assert_eq!(slot, ordinal[pool]);
            assert_eq!(
                placement.pairs.contains(&(layer, expert)),
                slot + (placement.spares[pool] as i32) < reference.counts[pool] as i32,
            );
            ordinal[pool] += 1;
        }
    }

    #[test]
    fn modeled_loss_counts_only_removed_routes() {
        let profile = Placement::control();
        let mut routes = b"QWRT\x01\0\0\0\0".to_vec();
        for _ in 0..BLOCKS {
            routes.extend(0..8);
        }
        let full = CONTROL_LAYERS as f64 / BLOCKS as f64;
        let (rate, loss) = profile.modeled_hits(&routes, u64::MAX).unwrap();
        assert_eq!((rate, loss), (full, 0.0));
        let (rate, loss) = profile.modeled_hits(&routes, 4 * SLOT_BYTES[0]).unwrap();
        assert_eq!(rate, 4.0 / (BLOCKS * 8) as f64);
        assert_eq!(loss, full - rate);
        routes[10] = routes[9];
        assert!(profile.modeled_hits(&routes, 0).is_err());
    }

    #[test]
    fn reducing_budget_drops_the_tail_in_profile_order() {
        let mut profile = Placement {
            pairs: vec![(0, 0), (32, 0), (1, 0)],
            name: String::new(),
            host_arena: true,
            spares: [0, 1, 0],
        };
        profile
            .fit_expert_budget(2 * SLOT_BYTES[0] + SLOT_BYTES[1])
            .unwrap();
        assert_eq!(profile.pairs, [(0, 0)]);
    }
}
