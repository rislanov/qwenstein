use super::{
    arena::ExpertArena,
    ffi::{self, ExpertSwap},
    placement::{Placement, pool},
    plan::{BLOCKS, EXPERTS},
};
use std::{collections::VecDeque, ffi::c_void, io, ptr};

const ROUND_CAP: usize = 8;
const ROUND_TOKENS: usize = 4;
const COUNTS: usize = BLOCKS * EXPERTS;

#[derive(Clone)]
struct Policy {
    scores: Vec<[f32; EXPERTS]>,
    previous: Vec<u32>,
    recent_demand: Vec<u8>,
    tokens: usize,
}

impl Policy {
    fn empty() -> Self {
        Self {
            scores: vec![[0.0; EXPERTS]; BLOCKS],
            previous: vec![0; COUNTS],
            recent_demand: vec![0; COUNTS],
            tokens: 0,
        }
    }

    fn observe(
        &mut self,
        ctx: *mut c_void,
        decay: f32,
        weight: f32,
        decode: bool,
    ) -> io::Result<()> {
        with_counts(ctx, |current| {
            for ((score, (&count, old)), recent) in self
                .scores
                .iter_mut()
                .flatten()
                .zip(current.iter().zip(&mut self.previous))
                .zip(&mut self.recent_demand)
            {
                let demand = count.wrapping_sub(*old);
                *score = *score * decay + weight * demand as f32;
                if decode {
                    *recent = ((*recent & 1) << 1) | u8::from(demand != 0);
                }
                *old = count;
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Swap {
    layer: u16,
    expert_in: u16,
    expert_out: u16,
    old_slot: i32,
    new_slot: i32,
}

impl Swap {
    fn reverse(self) -> Self {
        Self {
            layer: self.layer,
            expert_in: self.expert_out,
            expert_out: self.expert_in,
            old_slot: self.new_slot,
            new_slot: self.old_slot,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Round {
    boundary: usize,
    swaps: Vec<Swap>,
}

struct Anchor {
    policy: Policy,
    counts: Vec<u32>,
    pending: Option<Round>,
    resident: Vec<[bool; EXPERTS]>,
    generation: usize,
}

pub(super) struct CacheAnchor {
    policy: Policy,
    counts: Vec<u32>,
    pending: Option<Round>,
    rounds: Vec<Round>,
}

impl CacheAnchor {
    pub(super) fn bytes(&self) -> usize {
        self.policy.scores.capacity() * size_of::<[f32; EXPERTS]>()
            + self.policy.previous.capacity() * size_of::<u32>()
            + self.policy.recent_demand.capacity()
            + self.counts.capacity() * size_of::<u32>()
            + self.rounds.capacity() * size_of::<Round>()
            + self
                .rounds
                .iter()
                .chain(self.pending.iter())
                .map(|round| round.swaps.capacity() * size_of::<Swap>())
                .sum::<usize>()
    }

    pub(super) fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.bytes());
        let mut word = |value: u32| bytes.extend(value.to_le_bytes());
        word(self.policy.tokens as u32);
        for score in self.policy.scores.iter().flatten() {
            word(score.to_bits());
        }
        for &value in self.policy.previous.iter().chain(&self.counts) {
            word(value);
        }
        for &recent in &self.policy.recent_demand {
            word(u32::from(recent));
        }
        word(self.rounds.len() as u32);
        word(u32::from(self.pending.is_some()));
        for round in self.rounds.iter().chain(self.pending.iter()) {
            word(round.boundary as u32);
            word(round.swaps.len() as u32);
            for swap in &round.swaps {
                for value in [
                    u32::from(swap.layer),
                    u32::from(swap.expert_in),
                    u32::from(swap.expert_out),
                    swap.old_slot as u32,
                    swap.new_slot as u32,
                ] {
                    word(value);
                }
            }
        }
        bytes
    }

    pub(super) fn decode(bytes: &[u8], capacity: usize) -> io::Result<Self> {
        fn invalid() -> io::Error {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid cached adaptive placement",
            )
        }
        let mut words = bytes.chunks_exact(4);
        if !words.remainder().is_empty() {
            return Err(invalid());
        }
        let mut word = || {
            words
                .next()
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .ok_or_else(invalid)
        };
        let mut policy = Policy::empty();
        policy.tokens = word()? as usize;
        if policy.tokens > capacity {
            return Err(invalid());
        }
        for score in policy.scores.iter_mut().flatten() {
            *score = f32::from_bits(word()?);
            if !score.is_finite() {
                return Err(invalid());
            }
        }
        let mut counts = vec![0; COUNTS];
        for value in policy.previous.iter_mut().chain(&mut counts) {
            *value = word()?;
        }
        for recent in &mut policy.recent_demand {
            *recent = word()?.try_into().map_err(|_| invalid())?;
            if *recent > 3 {
                return Err(invalid());
            }
        }
        let length = word()? as usize;
        let pending = word()?;
        if length > capacity || pending > 1 {
            return Err(invalid());
        }
        let mut rounds = Vec::with_capacity(length + pending as usize);
        for _ in 0..length + pending as usize {
            let boundary = word()? as usize;
            let count = word()? as usize;
            if boundary > capacity + ROUND_TOKENS || !(1..=32).contains(&count) {
                return Err(invalid());
            }
            let mut swaps = Vec::with_capacity(count);
            for _ in 0..count {
                let [layer, expert_in, expert_out, old_slot, new_slot] =
                    [word()?, word()?, word()?, word()?, word()?];
                if layer as usize >= BLOCKS
                    || expert_in as usize >= EXPERTS
                    || expert_out as usize >= EXPERTS
                    || old_slot as usize >= 24 * EXPERTS
                    || new_slot as usize >= 24 * EXPERTS
                {
                    return Err(invalid());
                }
                swaps.push(Swap {
                    layer: layer as u16,
                    expert_in: expert_in as u16,
                    expert_out: expert_out as u16,
                    old_slot: old_slot as i32,
                    new_slot: new_slot as i32,
                });
            }
            rounds.push(Round { boundary, swaps });
        }
        if words.next().is_some() {
            return Err(invalid());
        }
        let pending = if pending == 1 { rounds.pop() } else { None };
        Ok(Self {
            policy,
            counts,
            pending,
            rounds,
        })
    }
}

#[test]
fn adaptive_cache_encoding_rejects_short_payloads() {
    let mut checkpoint = CacheAnchor {
        policy: Policy::empty(),
        counts: vec![0; COUNTS],
        pending: None,
        rounds: vec![],
    };
    checkpoint.counts[7] = 71;
    checkpoint.policy.scores[0][7] = 0.75;
    let bytes = checkpoint.encode();
    let restored = CacheAnchor::decode(&bytes, 4096).unwrap();
    assert_eq!(restored.counts[7], 71);
    assert_eq!(restored.policy.scores[0][7], 0.75);
    assert!(CacheAnchor::decode(&bytes[..bytes.len() - 4], 4096).is_err());
}

impl Anchor {
    fn empty(resident: &[[bool; EXPERTS]]) -> Self {
        Self {
            policy: Policy::empty(),
            counts: vec![0; COUNTS],
            pending: None,
            resident: resident.to_vec(),
            generation: 0,
        }
    }
}

pub(super) struct AdaptReplay {
    rounds: VecDeque<Round>,
    pending: Option<Round>,
}

pub(super) struct Adaptive {
    policy: Policy,
    resident: Vec<[bool; EXPERTS]>,
    initial: Vec<[bool; EXPERTS]>,
    anchor: Anchor,
    journal: Vec<Round>,
    pending: Option<Round>,
    spares: [usize; 3],
    swaps: usize,
    prefill_weight: f32,
    prefilling: bool,
    cache_rounds: Option<Vec<Round>>,
}

impl Adaptive {
    pub(super) fn disable_prefill_learning(&mut self) {
        self.prefill_weight = 0.0;
    }

    pub(super) fn reserve(&self) -> [usize; 3] {
        self.spares
    }

    pub fn new(ctx: *mut c_void, placement: &Placement, expanded: bool) -> io::Result<Self> {
        if placement.spares.iter().all(|&spares| spares == 0) {
            return Err(io::Error::other("adaptive placement needs spare slots"));
        }
        check_open(unsafe { ffi::qw_adapt_open(ctx) }, expanded)?;
        let mut resident = vec![[false; EXPERTS]; BLOCKS];
        for &(layer, expert) in &placement.pairs {
            resident[layer][expert] = true;
        }
        Ok(Self {
            policy: Policy::empty(),
            initial: resident.clone(),
            anchor: Anchor::empty(&resident),
            resident,
            journal: Vec::new(),
            pending: None,
            spares: placement.spares,
            swaps: 0,
            prefill_weight: 0.25,
            prefilling: false,
            cache_rounds: None,
        })
    }

    pub fn observe(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        position: usize,
    ) -> io::Result<()> {
        if self.prefilling {
            return Ok(());
        }
        self.policy.tokens += 1;
        if !self.policy.tokens.is_multiple_of(ROUND_TOKENS) {
            return Ok(());
        }
        self.policy.observe(ctx, 0.9, 1.0, true)?;
        self.schedule(ctx, arena, position + ROUND_TOKENS, ROUND_CAP)
    }

    pub fn begin_prefill(&mut self, ctx: *mut c_void, position: usize) -> io::Result<()> {
        self.advance(ctx, position, true)?;
        // Finish counting the preceding decode separately from the new message.
        self.policy.observe(ctx, 1.0, 1.0, false)?;
        self.prefilling = true;
        Ok(())
    }

    pub fn finish_prefill(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        position: usize,
        succeeded: bool,
    ) -> io::Result<()> {
        self.prefilling = false;
        if succeeded {
            self.policy.observe(ctx, 1.0, self.prefill_weight, false)?;
            if self.prefill_weight > 0.0 {
                self.schedule(ctx, arena, position, 32)?;
                // Finish publication before exposing the first generated ID to the caller.
                self.advance(ctx, position, true)?;
            }
        }
        Ok(())
    }

    fn schedule(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        boundary: usize,
        cap: usize,
    ) -> io::Result<()> {
        if self.pending.is_some() {
            return Ok(());
        }
        let mut candidates = Vec::with_capacity(BLOCKS);
        for (layer, (scores, resident)) in self.policy.scores.iter().zip(&self.resident).enumerate()
        {
            if self.spares[pool(layer)] == 0 {
                continue;
            }
            let best = (0..EXPERTS)
                .filter(|&expert| {
                    !resident[expert]
                        && (cap != ROUND_CAP
                            || self.policy.recent_demand[layer * EXPERTS + expert] == 3)
                })
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            let worst = (0..EXPERTS)
                .filter(|&expert| resident[expert])
                .min_by(|&a, &b| scores[a].total_cmp(&scores[b]));
            if let (Some(best), Some(worst)) = (best, worst) {
                let improvement = scores[best] - scores[worst];
                if improvement > 0.5 {
                    candidates.push((improvement, layer, best, worst));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut remaining = self.spares;
        let mut swaps = Vec::with_capacity(cap);
        for (_, layer, expert, victim) in candidates {
            let group = pool(layer);
            if remaining[group] == 0 {
                continue;
            }
            swaps.push(Swap {
                layer: layer as u16,
                expert_in: expert as u16,
                expert_out: victim as u16,
                new_slot: -1,
                old_slot: -1,
            });
            remaining[group] -= 1;
            if swaps.len() == cap {
                break;
            }
        }
        if !swaps.is_empty() {
            let mut round = Round { boundary, swaps };
            prepare(ctx, arena, &mut round)?;
            self.pending = Some(round);
        }
        Ok(())
    }

    pub fn advance(&mut self, ctx: *mut c_void, position: usize, prefill: bool) -> io::Result<()> {
        let Some(round) = &self.pending else {
            return Ok(());
        };
        if position < round.boundary && !prefill {
            return Ok(());
        }
        check(
            unsafe { ffi::qw_adapt_advance(ctx, i32::from(prefill)) },
            "activate adaptive expert slots",
        )?;
        let mut round = self.pending.take().unwrap();
        round.boundary = position;
        self.record_residency(&round);
        self.swaps += round.swaps.len();
        if let Some(rounds) = &mut self.cache_rounds {
            rounds.push(round.clone());
        }
        self.journal.push(round);
        Ok(())
    }

    fn record_residency(&mut self, round: &Round) {
        for swap in &round.swaps {
            let resident = &mut self.resident[swap.layer as usize];
            resident[swap.expert_in as usize] = true;
            resident[swap.expert_out as usize] = false;
        }
    }

    pub fn save(&mut self, ctx: *mut c_void) -> io::Result<()> {
        self.save_counts(snapshot_counts(ctx)?);
        Ok(())
    }

    fn save_counts(&mut self, counts: Vec<u32>) {
        self.anchor = Anchor {
            policy: self.policy.clone(),
            counts,
            pending: self.pending.clone(),
            resident: self.resident.clone(),
            generation: self.anchor.generation + self.journal.len(),
        };
        if self.prefilling && self.prefill_weight == 0.0 {
            // An interior fitted checkpoint can start another prefill. Its
            // prefix counters must not become decode demand at that boundary.
            self.anchor.policy.previous.clone_from(&self.anchor.counts);
        }
        self.journal.clear();
    }

    // Native model state must already be at position. Use the physical slots recorded
    // by the forward pass, since batched prefill borrows a fixed region of the arena.
    fn rewind(&mut self, ctx: *mut c_void, arena: &ExpertArena, position: usize) -> io::Result<()> {
        check(
            unsafe { ffi::qw_adapt_cancel(ctx) },
            "cancel queued expert slots",
        )?;
        self.pending = None;
        while let Some(round) = self.journal.last() {
            let mut reverse = Round {
                boundary: position,
                swaps: round.swaps.iter().map(|&swap| swap.reverse()).collect(),
            };
            prepare(ctx, arena, &mut reverse)?;
            check(
                unsafe { ffi::qw_adapt_advance(ctx, 0) },
                "restore expert slots",
            )?;
            self.record_residency(&reverse);
            self.swaps -= reverse.swaps.len();
            self.journal.pop();
            if let Some(rounds) = &mut self.cache_rounds {
                rounds.pop();
            }
        }
        if self.resident != self.anchor.resident {
            return Err(io::Error::other(
                "adaptive slot journal disagrees with checkpoint",
            ));
        }
        set_counts(ctx, &self.anchor.counts)
    }

    pub fn restore(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        position: usize,
    ) -> io::Result<()> {
        self.rewind(ctx, arena, position)?;
        self.prefilling = false;
        self.policy.clone_from(&self.anchor.policy);
        self.queue_recorded(ctx, arena, self.anchor.pending.clone())
    }

    pub fn begin_replay(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        position: usize,
    ) -> io::Result<AdaptReplay> {
        let replay = AdaptReplay {
            rounds: self.journal.clone().into(),
            pending: self.pending.clone(),
        };
        self.rewind(ctx, arena, position)?;
        Ok(replay)
    }

    pub fn replay_at(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        replay: &mut AdaptReplay,
        position: usize,
    ) -> io::Result<()> {
        if let Some(round) = replay.rounds.front() {
            if round.boundary < position {
                return Err(io::Error::other("adaptive replay missed a slot boundary"));
            }
            if round.boundary == position {
                self.queue_recorded(ctx, arena, replay.rounds.pop_front())?;
                self.advance(ctx, position, false)?;
            }
        }
        Ok(())
    }

    pub fn finish_replay(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        replay: AdaptReplay,
    ) -> io::Result<()> {
        if !replay.rounds.is_empty() {
            return Err(io::Error::other(
                "adaptive replay left unapplied expert slots",
            ));
        }
        self.queue_recorded(ctx, arena, replay.pending)
    }

    fn queue_recorded(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        round: Option<Round>,
    ) -> io::Result<()> {
        if let Some(mut round) = round {
            prepare(ctx, arena, &mut round)?;
            self.pending = Some(round);
        }
        Ok(())
    }

    pub fn reset(&mut self, ctx: *mut c_void) -> io::Result<()> {
        check(
            unsafe { ffi::qw_adapt_reset(ctx) },
            "reset adaptive expert cache",
        )?;
        self.resident.clone_from(&self.initial);
        self.policy = Policy::empty();
        self.anchor = Anchor::empty(&self.initial);
        self.journal.clear();
        self.pending = None;
        self.swaps = 0;
        self.prefilling = false;
        if let Some(rounds) = &mut self.cache_rounds {
            rounds.clear();
        }
        Ok(())
    }

    pub(super) fn enable_cache(&mut self) {
        self.cache_rounds = Some(Vec::new());
    }

    pub(super) fn cache_anchor(&self, ctx: *mut c_void) -> io::Result<CacheAnchor> {
        let mut policy = self.policy.clone();
        let counts = snapshot_counts(ctx)?;
        if self.prefilling && self.prefill_weight == 0.0 {
            policy.previous.clone_from(&counts);
        }
        Ok(CacheAnchor {
            policy,
            counts,
            pending: self.pending.clone(),
            rounds: self.cache_rounds.clone().unwrap_or_default(),
        })
    }

    pub(super) fn load_cache_anchor(
        &mut self,
        ctx: *mut c_void,
        arena: &ExpertArena,
        saved: &CacheAnchor,
        position: usize,
    ) -> io::Result<()> {
        // The native cursor is at zero while reconstructing physical slots.
        self.reset(ctx)?;
        for round in &saved.rounds {
            let mut publish = round.clone();
            publish.boundary = 0;
            self.queue_recorded(ctx, arena, Some(publish))?;
            self.advance(ctx, 0, true)?;
            // Physical reconstruction runs at zero. Preserve the logical
            // publication boundary for subsequent cache anchors.
            if let Some(last) = self.cache_rounds.as_mut().and_then(|r| r.last_mut()) {
                last.boundary = round.boundary;
            }
        }
        set_counts(ctx, &saved.counts)?;
        self.policy.clone_from(&saved.policy);
        self.queue_recorded(ctx, arena, saved.pending.clone())?;
        self.save_counts(saved.counts.clone());
        debug_assert!(
            saved
                .pending
                .as_ref()
                .is_none_or(|round| round.boundary >= position)
        );
        Ok(())
    }

    // Read only existing host records, and only when the monitor is enabled.
    // Prefer a promotion visible on the sampled map. Rounds have at most 32 swaps.
    pub(super) fn migration(&self, queued: bool) -> Option<[u16; 3]> {
        let round = if queued {
            self.pending.as_ref()
        } else {
            self.journal.last()
        }?;
        let s = round
            .swaps
            .iter()
            .find(|s| (12..24).contains(&s.layer) && s.expert_in < 48)
            .or_else(|| round.swaps.first())?;
        Some([s.layer, s.expert_in, s.expert_out])
    }

    pub(super) fn sampled_rows(&self) -> [u64; 12] {
        std::array::from_fn(|i| {
            self.resident[i + 12][..48]
                .iter()
                .rev()
                .fold(0, |bits, &active| (bits << 1) | u64::from(active))
        })
    }

    // Demand in the last completed adaptive observation window. Reading
    // this host-side policy requires no additional CUDA capture or fence.
    pub(super) fn sampled_demand(&self) -> [u64; 12] {
        std::array::from_fn(|i| {
            let start = (i + 12) * EXPERTS;
            self.policy.recent_demand[start..start + 48]
                .iter()
                .rev()
                .fold(0, |bits, &recent| (bits << 1) | u64::from(recent & 1))
        })
    }

    pub fn swaps(&self) -> usize {
        self.swaps
    }

    #[cfg(test)]
    pub fn test_journal(&self) -> (usize, bool, String) {
        (
            self.journal.len(),
            self.pending.is_some(),
            format!("{:?} {:?}", self.journal, self.pending),
        )
    }
}

#[cfg(test)]
fn empty_test_adaptive() -> Adaptive {
    Adaptive {
        policy: Policy::empty(),
        resident: Vec::new(),
        initial: Vec::new(),
        anchor: Anchor::empty(&[]),
        journal: Vec::new(),
        pending: None,
        spares: [0; 3],
        swaps: 0,
        prefill_weight: 0.0,
        prefilling: true,
        cache_rounds: None,
    }
}

#[cfg(test)]
#[test]
fn migration_sample_distinguishes_submission_from_publication() {
    let mut adaptive = empty_test_adaptive();
    let swap = Swap {
        layer: 39,
        expert_in: 255,
        expert_out: 9,
        old_slot: 2,
        new_slot: 3,
    };
    adaptive.pending = Some(Round {
        boundary: 4,
        swaps: vec![swap],
    });
    assert_eq!(adaptive.migration(true), Some([39, 255, 9]));
    assert_eq!(adaptive.migration(false), None);
    let mut round = adaptive.pending.take().unwrap();
    round.swaps.push(Swap {
        layer: 12,
        expert_in: 47,
        ..swap
    });
    adaptive.journal.push(round);
    assert_eq!(adaptive.migration(false), Some([12, 47, 9]));
    assert_eq!(adaptive.migration(true), None);
}

#[cfg(test)]
#[test]
fn fitted_prefill_anchor_keeps_prefill_counts_out_of_decode_learning() {
    let mut adaptive = empty_test_adaptive();
    adaptive.policy.previous[7] = 97;
    adaptive.policy.scores[0][7] = 4.0;
    let mut counts = vec![0; COUNTS];
    counts[7] = 512;
    adaptive.save_counts(counts.clone());
    assert_eq!(adaptive.anchor.policy.previous[7], 512);
    assert_eq!(adaptive.policy.previous[7], 97);
    assert_eq!(adaptive.anchor.policy.scores[0][7], 4.0);
    assert_eq!(adaptive.anchor.counts, counts);

    adaptive.prefilling = false;
    adaptive.save_counts(counts.clone());
    assert_eq!(adaptive.anchor.policy.previous[7], 97);

    adaptive.prefilling = true;
    adaptive.prefill_weight = 0.25;
    adaptive.save_counts(counts);
    assert_eq!(adaptive.anchor.policy.previous[7], 97);
}

fn prepare(ctx: *mut c_void, arena: &ExpertArena, round: &mut Round) -> io::Result<()> {
    let mut native: Vec<_> = round
        .swaps
        .iter()
        .map(|swap| {
            let [gate, up, down] = arena
                .planes(swap.layer as usize, swap.expert_in as usize)
                .map(|plane| plane.as_ptr().cast());
            ExpertSwap {
                layer: i32::from(swap.layer),
                expert: i32::from(swap.expert_in),
                victim: i32::from(swap.expert_out),
                old_slot: swap.old_slot,
                new_slot: swap.new_slot,
                gate,
                up,
                down,
            }
        })
        .collect();
    check(
        unsafe {
            ffi::qw_adapt_swap(
                ctx,
                native.as_mut_ptr(),
                native.len() as i32,
                round.boundary as u32,
            )
        },
        "prepare adaptive expert slots",
    )?;
    for (swap, prepared) in round.swaps.iter_mut().zip(native) {
        swap.old_slot = prepared.old_slot;
        swap.new_slot = prepared.new_slot;
    }
    Ok(())
}

fn with_counts<T>(ctx: *mut c_void, read: impl FnOnce(&[u32]) -> T) -> io::Result<T> {
    let mut data = ptr::null();
    check(
        unsafe { ffi::qw_adapt_counts(ctx, &mut data) },
        "read adaptive route counters",
    )?;
    // This snapshot remains in native pinned storage until the next read.
    Ok(read(unsafe { std::slice::from_raw_parts(data, COUNTS) }))
}

pub(super) fn snapshot_counts(ctx: *mut c_void) -> io::Result<Vec<u32>> {
    with_counts(ctx, <[u32]>::to_vec)
}

pub(super) fn set_counts(ctx: *mut c_void, counts: &[u32]) -> io::Result<()> {
    assert_eq!(counts.len(), COUNTS);
    check(
        unsafe { ffi::qw_adapt_set_counts(ctx, counts.as_ptr()) },
        "restore adaptive route counters",
    )
}

fn check_open(code: i32, expanded: bool) -> io::Result<()> {
    // Only an expanded trial can retry the original fitted plan here.
    const LABEL: &str = "initialize adaptive expert cache";
    if expanded {
        super::engine::status(code, LABEL)
    } else {
        check(code, LABEL)
    }
}

#[cfg(test)]
#[test]
fn expanded_v1_adaptive_open_retry() {
    use io::ErrorKind::{Other, OutOfMemory};

    check_open(0, true).unwrap();
    assert_eq!(check_open(2, true).unwrap_err().kind(), OutOfMemory);
    assert_eq!(check_open(3, true).unwrap_err().kind(), Other);
    assert_eq!(check_open(2, false).unwrap_err().kind(), Other);
}

fn check(code: i32, label: &str) -> io::Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("{label}: backend status {code}")))
    }
}
