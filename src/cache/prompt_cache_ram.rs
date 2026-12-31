use super::*;
use crate::runtime::adapt::CacheAnchor;
use std::{collections::VecDeque, ffi::c_void};

const GIB: usize = 1 << 30;
const FREE_FLOOR: usize = 8 * GIB;

fn usable(limit: usize, free: usize) -> usize {
    if free < FREE_FLOOR { 0 } else { limit }
}

#[cfg(windows)]
pub(super) fn physical_memory() -> Option<(usize, usize)> {
    use crate::host_memory::HostAvailability;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetPhysicallyInstalledSystemMemory(total_kib: *mut u64) -> i32;
    }
    let mut total_kib = 0;
    if unsafe { GetPhysicallyInstalledSystemMemory(&mut total_kib) } == 0 {
        return None;
    }
    Some((
        (total_kib as usize).checked_mul(1024)?,
        HostAvailability::current().ok()?.physical,
    ))
}

#[cfg(not(windows))]
pub(super) fn physical_memory() -> Option<(usize, usize)> {
    let memory = std::fs::read_to_string("/proc/meminfo").ok()?;
    let bytes = |name: &str| {
        memory.lines().find_map(|line| {
            line.strip_prefix(name)?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()?
                .checked_mul(1024)
        })
    };
    Some((bytes("MemTotal:")?, bytes("MemAvailable:")?))
}

pub(super) fn default_ram(total: usize, model_bytes: usize) -> usize {
    (16 * GIB)
        .min(total / 4)
        .min(total.saturating_sub(model_bytes).saturating_sub(16 * GIB))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    Cut([usize; 2]),
    Chunk([usize; 2]),
    Prompt,
    Answer,
}

impl Kind {
    fn matches(self, position: usize, requested: [usize; 2]) -> bool {
        let known = match self {
            Self::Cut(schedule) if requested.contains(&position) => schedule,
            Self::Cut(_) => return false,
            Self::Chunk(schedule) => schedule,
            Self::Prompt | Self::Answer => return true,
        };
        let relevant =
            |schedule: [usize; 2]| schedule.map(|cut| if cut <= position { cut } else { 0 });
        relevant(requested) == relevant(known)
    }

    pub(super) fn canonical(self) -> bool {
        matches!(self, Self::Cut(_) | Self::Chunk(_))
    }
}

pub(super) struct Point {
    pub(super) position: usize,
    pub(super) kind: Kind,
    pub(super) state: Vec<u8>,
    pub(super) adapt: Option<CacheAnchor>,
}

impl Point {
    fn bytes(&self) -> usize {
        self.state.capacity() + self.adapt.as_ref().map_or(0, CacheAnchor::bytes)
    }
}

pub(super) struct Entry {
    pub(super) ids: Vec<u32>,
    pub(super) points: Vec<Point>,
    pub(super) history: Vec<u8>,
    pub(super) owner: Option<String>,
}

impl Entry {
    pub(super) fn bytes(&self) -> usize {
        self.ids.capacity() * size_of::<u32>()
            + self.history.capacity()
            + self.points.capacity() * size_of::<Point>()
            + self.points.iter().map(Point::bytes).sum::<usize>()
            + self.owner.as_ref().map_or(0, String::capacity)
            + size_of::<Entry>()
    }

    fn shared(&self) -> bool {
        self.points
            .iter()
            .all(|point| matches!(point.kind, Kind::Cut(_)))
    }
}

fn oldest_ordinary(stored: &VecDeque<Entry>) -> Option<usize> {
    stored.iter().position(|entry| !entry.shared())
}

fn retain_owner(owner: Option<&str>, room: impl FnOnce(usize) -> bool) -> Option<String> {
    owner.and_then(|owner| room(owner.len()).then(|| owner.to_owned()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Source {
    Live(usize),
    Stored(usize, usize),
    Disk(usize, usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Match {
    pub(super) source: Source,
    pub(super) position: usize,
    pub(super) preferred: bool,
}

// The server serializes turns. Rewinding restores the mutable tail and cursors,
// leaving append-only KV and completed index groups intact until the next write.
// This point must be consumed or dropped before that write, never parked or flushed.
struct Retry {
    point: Point,
    chunks: Vec<Point>,
    ids: Vec<u32>,
    owner: Option<String>,
    cuts: [usize; 2],
    first: u32,
}

impl Retry {
    fn bytes(&self) -> usize {
        self.point.bytes()
            + self.chunks.capacity() * size_of::<Point>()
            + self.chunks.iter().map(Point::bytes).sum::<usize>()
            + self.ids.capacity() * size_of::<u32>()
            + self.owner.as_ref().map_or(0, String::capacity)
    }
}

impl RamCache {
    fn detach_prompt(
        &mut self,
        tokens: &[u32],
        base: usize,
        (end, first): (usize, u32),
        cuts: [usize; 2],
        owner: Option<String>,
    ) -> Option<Retry> {
        // Keep the existing path for short suffixes after a reusable cut or turn.
        let frontier = cuts.into_iter().fold(base, usize::max);
        if end.saturating_sub(frontier) < 1024
            || end > tokens.len()
            || (base != 0 && !self.live.iter().any(|p| p.position == base))
        {
            return None;
        }
        let index = self
            .live
            .iter()
            .position(|p| p.kind == Kind::Prompt && p.position == end)?;
        let additional = size_of_val(&tokens[..end]) + owner.as_ref().map_or(0, String::capacity);
        if self.bytes().saturating_add(additional) > usable(self.limit, (self.available)()) {
            return None;
        }
        let mut ids = Vec::new();
        ids.try_reserve_exact(end).ok()?;
        ids.extend_from_slice(&tokens[..end]);
        let point = self.live.remove(index);
        // A successful retry skips the prefill that would recreate these edit
        // points. Move only points in the rolled-back interval. Their payloads
        // are already charged to live, but the new vector needs its own space.
        let eligible =
            |p: &Point| base < p.position && p.position < end && matches!(p.kind, Kind::Chunk(_));
        let count = self.live.iter().filter(|p| eligible(p)).count();
        let mut chunks = Vec::new();
        if chunks.try_reserve_exact(count).is_ok()
            && self
                .bytes()
                .saturating_add(point.bytes())
                .saturating_add(additional)
                .saturating_add(chunks.capacity() * size_of::<Point>())
                <= usable(self.limit, (self.available)())
        {
            chunks.extend(self.live.extract_if(.., |p| eligible(p)));
        } else {
            chunks = Vec::new();
        }
        Some(Retry {
            point,
            chunks,
            ids,
            owner,
            cuts,
            first,
        })
    }

    fn take_retry(
        &mut self,
        prompt: &[u32],
        cuts: [usize; 2],
        owner: Option<&str>,
    ) -> Option<Retry> {
        let retry = self.retry.take()?;
        (retry.owner.as_deref() == owner
            && retry.cuts == cuts
            && retry.ids == prompt
            && self.bytes().saturating_add(retry.bytes()) <= usable(self.limit, (self.available)()))
        .then_some(retry)
    }
}

impl Session<'_> {
    // Loading a RAM point also replaces the native recovery checkpoint. Reload
    // the former frontier if a retry fails, including a second disconnect.
    fn load_retry_frontier(&mut self, position: usize) -> io::Result<Option<io::Error>> {
        let ctx = self.context.0.as_ptr();
        // RESET alone is idempotent. Finish restoring the frontier before
        // reporting its transient error. Never replay adaptive work on error.
        let deferred = rewind(&self.context, RESET, 0)?;
        let generation = self.generation()?;
        let cache = generation.ram_cache.as_mut().unwrap();
        let point = cache
            .live
            .iter()
            .rev()
            .find(|p| p.position == position)
            .ok_or_else(|| io::Error::other("missing retry frontier"))?;
        if let (Some(adapt), ExpertSource::Arena(arena), Some(saved)) = (
            &mut generation.adapt,
            &generation.experts,
            point.adapt.as_ref(),
        ) {
            adapt.load_cache_anchor(ctx, arena, saved, position)?;
        }
        cache.staging.load(ctx, position, &point.state)?;
        generation.tokens.truncate(position);
        cache.truncate(position);
        generation.saved = Some(position);
        generation.saved_boolean_prefix = false;
        generation.clear_prefill_replay();
        Ok(deferred)
    }

    fn restore_retry_base(&mut self, base: usize) -> io::Result<()> {
        if base != 0 {
            match self.load_retry_frontier(base) {
                Ok(deferred) => return deferred.map_or(Ok(()), Err),
                Err(error) => {
                    self.invalidate_retry_frontier()?;
                    return Err(error);
                }
            }
        }
        self.invalidate_retry_frontier()
    }

    fn invalidate_retry_frontier(&mut self) -> io::Result<()> {
        // A second failure during reset must not leave a tentative point
        // available to begin(), parking or an idle disk save.
        let generation = self.generation()?;
        generation.saved = None;
        generation.tokens.clear();
        generation.clear_prefill_replay();
        if let Some(cache) = &mut generation.ram_cache {
            cache.truncate(0);
            cache.retry = None;
            cache.owner = None;
        }
        self.reset()
    }

    #[cfg(test)]
    pub(super) fn damage_retry_for_test(&mut self) {
        let cache = self.generation().unwrap().ram_cache.as_mut().unwrap();
        cache.retry.as_mut().unwrap().point.state.pop();
    }

    pub(crate) fn restore_cancelled_prompt(
        &mut self,
        prompt: &[u32],
        cuts: [usize; 2],
        owner: Option<&str>,
    ) -> io::Result<Option<u32>> {
        let generation = self.generation()?;
        let Some(cache) = &mut generation.ram_cache else {
            return Ok(None);
        };
        let Some(retry) = cache.take_retry(prompt, cuts, owner) else {
            return Ok(None);
        };
        let base = generation.tokens.len();
        if !prompt.starts_with(&generation.tokens)
            || retry.point.adapt.is_some() != generation.adapt.is_some()
            || (base != 0 && !cache.live.iter().any(|p| p.position == base))
        {
            return Ok(None);
        }
        // Detaching these points left their capacity in live.
        cache.live.extend(retry.chunks);
        cache.live.push(retry.point);
        match self.load_retry_frontier(prompt.len()) {
            Ok(None) => {}
            Ok(Some(error)) | Err(error) => {
                self.restore_retry_base(base)?;
                return Err(error);
            }
        }
        // Reuse the capacity reserved for the session, including decode.
        self.generation()?
            .tokens
            .extend_from_slice(&retry.ids[base..]);
        Ok(Some(retry.first))
    }

    pub(crate) fn rollback_chat(
        &mut self,
        base: usize,
        interrupted: Option<(usize, u32)>,
        cuts: [usize; 2],
        owner: Option<String>,
    ) -> io::Result<()> {
        let generation = self.generation()?;
        let retry = interrupted.and_then(|prediction| {
            generation.ram_cache.as_mut()?.detach_prompt(
                &generation.tokens,
                base,
                prediction,
                cuts,
                owner,
            )
        });
        if generation.saved.unwrap_or(0) != base {
            self.restore_retry_base(base)?;
        } else {
            self.discard_ram_suffix()?;
        }
        if let Some(cache) = &mut self.generation()?.ram_cache {
            cache.retry = retry;
        }
        Ok(())
    }
}

pub(super) struct RamCache {
    retry: Option<Retry>,
    pub(super) staging: prompt_cache::Staging,
    pub(super) live: Vec<Point>,
    pub(super) stored: VecDeque<Entry>,
    pub(super) owner: Option<String>,
    idle: Option<prompt_cache_disk::IdleRecord>,
    pub(super) preload: Option<prompt_cache_disk::CachePreload>,
    pub(super) disk: Option<prompt_cache_disk::Archive>,
    limit: usize,
    available: fn() -> usize,
}

fn available() -> usize {
    #[cfg(windows)]
    {
        crate::host_memory::HostAvailability::current().map_or(0, |current| current.physical)
    }
    #[cfg(not(windows))]
    {
        physical_memory().map_or(0, |(_, free)| free)
    }
}

impl Session<'_> {
    pub(crate) fn prepare_prompt_cache_preload(
        path: &Path,
        capacity: usize,
        limit: usize,
    ) -> io::Result<Option<prompt_cache_disk::CachePreload>> {
        let available = physical_memory().map_or(0, |(_, free)| free);
        prompt_cache_disk::preload(
            path,
            capacity,
            (limit / 4).min(available.saturating_sub(FREE_FLOOR)),
        )
    }

    pub(crate) fn attach_prompt_cache_preload(
        &mut self,
        preload: Option<prompt_cache_disk::CachePreload>,
    ) -> io::Result<()> {
        if let Some(cache) = &mut self.generation()?.ram_cache {
            cache.preload = preload;
            cache.receive_preload();
        }
        Ok(())
    }

    pub(crate) fn service_prompt_cache(&mut self, cancel_idle: bool) -> bool {
        let Some(cache) = self.generation.as_mut().and_then(|g| g.ram_cache.as_mut()) else {
            return false;
        };
        cache.receive_preload();
        match cache.finish_idle(cancel_idle) {
            Some(Ok(bytes)) if bytes != 0 => {
                eprintln!("qwenstein prompt cache idle save bytes={bytes}");
                true
            }
            Some(Err(error)) if error.kind() != io::ErrorKind::Interrupted => {
                eprintln!("qwenstein could not persist idle prompt: {error}");
                false
            }
            _ => false,
        }
    }

    pub(crate) fn start_idle_prompt_save(
        &mut self,
        interrupted: impl FnMut() -> bool,
    ) -> io::Result<bool> {
        let ctx = self.context.0.as_ptr();
        let generation = self.generation()?;
        if generation.saved_boolean_prefix || generation.saved != Some(generation.tokens.len()) {
            return Ok(false);
        }
        match &mut generation.ram_cache {
            Some(cache) => cache.start_idle(
                ctx,
                &generation.tokens,
                generation.adapt.as_ref(),
                interrupted,
            ),
            None => Ok(false),
        }
    }

    pub(crate) fn prioritize_prompt_cache_request(&mut self) {
        if let Some(cache) = self.generation.as_mut().and_then(|g| g.ram_cache.as_mut()) {
            cache.receive_preload();
            cache.cancel_preload();
        }
    }

    pub(crate) fn stop_prompt_cache_background(&mut self) {
        if let Some(cache) = self.generation.as_mut().and_then(|g| g.ram_cache.as_mut()) {
            cache.stop_background();
        }
    }
}

impl RamCache {
    pub(super) fn new(staging: prompt_cache::Staging, limit: usize) -> Self {
        Self {
            staging,
            retry: None,
            live: Vec::new(),
            stored: VecDeque::new(),
            owner: None,
            idle: None,
            preload: None,
            disk: None,
            limit,
            available,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.retry.as_ref().map_or(0, Retry::bytes)
            + self.live.capacity() * size_of::<Point>()
            + self.live.iter().map(Point::bytes).sum::<usize>()
            + self.stored.iter().map(Entry::bytes).sum::<usize>()
            + self.owner.as_ref().map_or(0, String::capacity)
    }

    fn make_room(&mut self, additional: usize) -> bool {
        if additional > self.limit {
            return false;
        }
        while self.bytes().saturating_add(additional) > usable(self.limit, (self.available)()) {
            if self.retry.take().is_some() {
                continue;
            }
            let ordinary = oldest_ordinary(&self.stored);
            let live = self
                .live
                .iter()
                .position(|point| !matches!(point.kind, Kind::Cut(_)));
            if ordinary.is_none()
                && let Some(index) = live
            {
                self.live.remove(index);
            } else if let Some(index) = ordinary.or_else(|| (!self.stored.is_empty()).then_some(0))
            {
                let entry = self.stored.remove(index).unwrap();
                if let Some(disk) = &mut self.disk
                    && let Err(error) = disk.store(&entry)
                {
                    eprintln!("qwenstein could not persist a cached session: {error}");
                }
            } else if !self.live.is_empty() {
                self.live.remove(0);
            } else {
                return false;
            }
        }
        true
    }

    pub(super) fn relieve_pressure(&mut self) {
        self.make_room(0);
    }

    pub(super) fn receive_preload(&mut self) {
        let Some(completed) = self
            .preload
            .as_mut()
            .zip(self.disk.as_ref())
            .and_then(|(task, archive)| task.take_ready(archive))
        else {
            return;
        };
        self.preload = None;
        if let Ok(entries) = completed {
            let limit = usable(self.limit, (self.available)());
            let mut count = 0;
            let mut bytes = 0;
            for entry in entries.into_iter().rev() {
                let size = entry.bytes();
                if self.bytes().saturating_add(size) <= limit && bytes + size <= self.limit / 4 {
                    bytes += size;
                    count += 1;
                    self.stored.push_back(entry);
                }
            }
            eprintln!("qwenstein prompt cache preload entries={count} bytes={bytes}");
        }
    }

    pub(super) fn cancel_preload(&self) {
        if let Some(task) = &self.preload {
            task.cancel();
        }
    }

    pub(super) fn start_idle(
        &mut self,
        ctx: *mut c_void,
        tokens: &[u32],
        adaptive: Option<&Adaptive>,
        mut interrupted: impl FnMut() -> bool,
    ) -> io::Result<bool> {
        let Some(disk) = &self.disk else {
            return Ok(false);
        };
        let position = tokens.len();
        let history_size = prompt_cache::history_bytes(position);
        let size = history_size
            .saturating_add(self.staging.bytes())
            .saturating_add(size_of_val(tokens));
        if self.idle.is_some()
            || position == 0
            || size as u64 > disk.limit()
            || size > (self.available)().saturating_sub(FREE_FLOOR)
        {
            return Ok(false);
        }
        if interrupted() {
            return Ok(false);
        }
        let state = self.staging.save(ctx, position)?;
        let adapt = adaptive.map(|a| a.cache_anchor(ctx)).transpose()?;
        let mut history = Vec::new();
        history
            .try_reserve_exact(history_size)
            .map_err(io::Error::other)?;
        if interrupted() {
            return Ok(false);
        }
        let result = self.staging.stream_history(ctx, true, position, |block| {
            if interrupted() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            history.extend_from_slice(block);
            Ok(())
        });
        if result
            .as_ref()
            .is_err_and(|error| error.kind() == io::ErrorKind::Interrupted)
            || interrupted()
        {
            return Ok(false);
        }
        result?;
        self.idle = Some(disk.stage_idle(Entry {
            ids: tokens.to_vec(),
            points: vec![Point {
                position,
                kind: Kind::Answer,
                state,
                adapt,
            }],
            history,
            owner: self.owner.clone(),
        })?);
        Ok(true)
    }

    pub(super) fn finish_idle(&mut self, cancel: bool) -> Option<io::Result<u64>> {
        let idle = self.idle.as_mut()?;
        if cancel {
            idle.cancel();
        }
        let result = self.disk.as_mut()?.finish_idle(idle)?;
        self.idle = None;
        Some(result)
    }

    pub(super) fn stop_background(&mut self) {
        self.preload = None;
        self.idle = None;
    }

    pub(super) fn truncate(&mut self, position: usize) {
        self.live.retain(|point| point.position <= position);
    }

    pub(super) fn set_owner(&mut self, owner: Option<&str>) {
        self.owner = None;
        self.owner = retain_owner(owner, |bytes| self.make_room(bytes));
    }

    pub(super) fn capture(
        &mut self,
        ctx: *mut c_void,
        tokens: &[u32],
        kind: Kind,
        adaptive: Option<&Adaptive>,
    ) -> io::Result<()> {
        let position = tokens.len();
        let shared = matches!(kind, Kind::Cut(_));
        let persist = shared && self.disk.is_some();
        if self.limit == 0 && !persist {
            return Ok(());
        }
        if shared
            && self.stored.iter().any(|entry| {
                entry.ids == tokens
                    && entry.shared()
                    && entry.points.iter().any(|point| point.kind == kind)
            })
        {
            return Ok(());
        }
        if self
            .live
            .iter()
            .any(|point| point.position == position && point.kind == kind)
            || matches!(kind, Kind::Chunk(_))
                && self
                    .live
                    .iter()
                    .rev()
                    .find(|point| matches!(point.kind, Kind::Chunk(_)))
                    .is_some_and(|point| position.saturating_sub(point.position) < 16_384)
        {
            return Ok(());
        }
        self.live
            .retain(|point| point.kind != kind || kind.canonical());
        let adapt = adaptive.map(|a| a.cache_anchor(ctx)).transpose()?;
        let required = self.staging.bytes() + adapt.as_ref().map_or(0, CacheAnchor::bytes);
        let shared_bytes = if shared {
            prompt_cache::history_bytes(position) + size_of_val(tokens) + size_of::<Entry>()
        } else {
            0
        };
        let keep = self.make_room(required + size_of::<Point>() + shared_bytes);
        if !keep && !persist {
            return Ok(());
        }
        let state = self.staging.save(ctx, position)?;
        let point = Point {
            position,
            kind,
            state,
            adapt,
        };
        if shared && keep {
            let entry = Entry {
                ids: tokens.to_vec(),
                points: vec![point],
                history: self.staging.save_history(ctx, position)?,
                owner: None,
            };
            if let Some(disk) = &mut self.disk
                && let Err(error) = disk.store(&entry)
            {
                eprintln!("qwenstein could not persist the shared prefix: {error}");
            }
            self.stored.push_back(entry);
            return Ok(());
        }
        if persist {
            self.persist(ctx, tokens, &point, None);
        }
        if keep
            && self
                .bytes()
                .saturating_add(point.bytes() + size_of::<Point>())
                <= self.limit
        {
            self.live.try_reserve_exact(1).map_err(io::Error::other)?;
            self.live.push(point);
        }
        Ok(())
    }

    fn persist(&mut self, ctx: *mut c_void, tokens: &[u32], point: &Point, owner: Option<&str>) {
        if let Some(disk) = &mut self.disk
            && let Err(error) =
                disk.write_record(tokens, std::slice::from_ref(point), owner, |file| {
                    self.staging
                        .stream_history(ctx, true, tokens.len(), |bytes| file.write_all(bytes))
                })
        {
            eprintln!("qwenstein could not persist prompt state: {error}");
        }
    }

    pub(super) fn disk_only(&self) -> bool {
        self.limit == 0 && self.disk.is_some()
    }

    pub(super) fn persist_frontier(
        &mut self,
        ctx: *mut c_void,
        tokens: &[u32],
        adaptive: Option<&Adaptive>,
    ) -> io::Result<()> {
        let position = tokens.len();
        let state = self.staging.save(ctx, position)?;
        let adapt = adaptive.map(|a| a.cache_anchor(ctx)).transpose()?;
        let point = Point {
            position,
            kind: Kind::Answer,
            state,
            adapt,
        };
        let owner = self.owner.clone();
        self.persist(ctx, tokens, &point, owner.as_deref());
        Ok(())
    }

    pub(super) fn retain_loaded(&mut self, point: Point) {
        if self.make_room(point.bytes() + size_of::<Point>()) {
            self.live.push(point);
        }
    }

    pub(super) fn flush(&mut self) {
        if let Some(disk) = &mut self.disk {
            for entry in &self.stored {
                if let Err(error) = disk.store(entry) {
                    eprintln!("qwenstein could not flush prompt cache: {error}");
                }
            }
        }
    }

    pub(super) fn park(
        &mut self,
        ctx: *mut c_void,
        tokens: &[u32],
        reserved: usize,
    ) -> io::Result<()> {
        let Some(position) = self.live.iter().map(|point| point.position).max() else {
            return Ok(());
        };
        let needed = prompt_cache::history_bytes(position)
            + position * size_of::<u32>()
            + size_of::<Entry>();
        if self.make_room(needed.saturating_add(reserved)) && !self.live.is_empty() {
            let ids = tokens[..position].to_vec();
            let history = self.staging.save_history(ctx, position)?;
            self.stored.push_back(Entry {
                ids,
                history,
                points: std::mem::take(&mut self.live),
                owner: self.owner.take(),
            });
        } else {
            self.live.clear();
            self.owner = None;
        }
        Ok(())
    }

    pub(super) fn best(
        &self,
        tokens: &[u32],
        prompt: &[u32],
        cuts: [usize; 2],
        owner: Option<&str>,
    ) -> Option<Match> {
        let prefix = |tokens: &[u32]| {
            prompt
                .iter()
                .zip(tokens)
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt.len() - 1)
        };
        let best = |points: &[Point], prefix, preferred| {
            points
                .iter()
                .enumerate()
                .filter(|(_, point)| {
                    point.position <= prefix && point.kind.matches(point.position, cuts)
                })
                .max_by_key(|(_, point)| point.position)
                .map(|(index, point)| (index, point.position, preferred))
        };
        let preferred = |record: Option<&str>| owner.is_some() && owner == record;
        let live = best(&self.live, prefix(tokens), preferred(self.owner.as_deref())).map(
            |(index, position, preferred)| Match {
                source: Source::Live(index),
                position,
                preferred,
            },
        );
        let disk = self
            .disk
            .iter()
            .flat_map(|disk| disk.records.iter().enumerate())
            .filter_map(|(entry_index, entry)| {
                let matched = prefix(&entry.ids);
                entry
                    .points
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.position <= matched && p.kind.matches(p.position, cuts))
                    .max_by_key(|(_, p)| p.position)
                    .map(|(index, point)| {
                        (
                            Match {
                                source: Source::Disk(entry_index, index),
                                position: point.position,
                                preferred: preferred(entry.owner.as_deref()),
                            },
                            entry.bytes,
                        )
                    })
            })
            .max_by_key(|(hit, bytes)| (hit.position, hit.preferred, std::cmp::Reverse(*bytes)))
            .map(|(hit, _)| hit);
        disk.into_iter()
            .chain(
                self.stored
                    .iter()
                    .enumerate()
                    .filter_map(|(entry_index, entry)| {
                        best(
                            &entry.points,
                            prefix(&entry.ids),
                            preferred(entry.owner.as_deref()),
                        )
                        .map(|(index, position, preferred)| Match {
                            source: Source::Stored(entry_index, index),
                            position,
                            preferred,
                        })
                    }),
            )
            .chain(live)
            .max_by_key(|hit| (hit.position, hit.preferred))
    }
}

#[test]
fn ram_policy_reserves_model_and_system_budget() {
    assert_eq!(default_ram(64 * GIB, 23 * GIB), 16 * GIB);
    assert_eq!(default_ram(32 * GIB, 21 * GIB), 0);
    assert_eq!(default_ram(40 * GIB, 22 * GIB), 2 * GIB);
    let fake_available = |bytes| usable(16 * GIB, bytes);
    assert_eq!(fake_available(8 * GIB - 1), 0);
    assert_eq!(fake_available(8 * GIB), 16 * GIB);
}

#[test]
fn shared_points_outlast_ordinary_entries() {
    let entry = |kind| Entry {
        ids: Vec::new(),
        history: Vec::new(),
        owner: None,
        points: vec![Point {
            position: 1024,
            kind,
            state: Vec::new(),
            adapt: None,
        }],
    };
    let mut records = VecDeque::from([entry(Kind::Cut([0, 1024])), entry(Kind::Answer)]);
    assert_eq!(oldest_ordinary(&records), Some(1));
    records.pop_back();
    assert_eq!(oldest_ordinary(&records), None);
}

#[test]
fn owner_hint_must_fit_remaining_ram() {
    assert_eq!(retain_owner(Some("a"), |bytes| bytes == 0), None);
    assert_eq!(retain_owner(Some("аб"), |bytes| bytes <= 3), None);
    assert_eq!(
        retain_owner(Some("аб"), |bytes| bytes <= 4).as_deref(),
        Some("аб")
    );
}

#[cfg(test)]
fn policy_point(position: usize, kind: Kind) -> Point {
    Point {
        position,
        kind,
        state: vec![0; 16],
        adapt: None,
    }
}

#[cfg(test)]
fn policy_cache() -> RamCache {
    let mut cache = RamCache::new(prompt_cache::Staging::for_ram_policy_test(), 0);
    cache.available = || FREE_FLOOR;
    cache
}

#[test]
fn ram_cache_evicts_ordinary_entries_at_the_budget_boundary() {
    let entry = |id, kind| Entry {
        ids: vec![id],
        history: vec![0; 16],
        points: vec![policy_point(1, kind)],
        owner: None,
    };
    let mut cache = policy_cache();
    cache.stored.extend([
        entry(1, Kind::Cut([0, 1])),
        entry(2, Kind::Answer),
        entry(3, Kind::Answer),
    ]);
    cache.limit = cache.bytes();
    assert!(cache.make_room(0));
    assert_eq!(cache.stored.len(), 3);
    assert!(!cache.make_room(cache.limit + 1));
    assert_eq!(cache.stored.len(), 3);
    assert!(cache.make_room(1));
    assert_eq!(
        cache
            .stored
            .iter()
            .map(|entry| entry.ids[0])
            .collect::<Vec<_>>(),
        [1, 3]
    );
    assert!(cache.bytes() < cache.limit);
    cache.available = || FREE_FLOOR - 1;
    cache.relieve_pressure();
    assert_eq!(cache.bytes(), 0);
}

#[test]
fn ram_cache_matches_token_history_before_owner_and_rechecks_shared_cuts() {
    let mut cache = policy_cache();
    let boundary = [0, 3];
    let points = || {
        vec![
            policy_point(3, Kind::Cut(boundary)),
            policy_point(4, Kind::Answer),
        ]
    };
    cache.stored.push_back(Entry {
        ids: vec![11, 22, 33, 44],
        points: points(),
        history: Vec::new(),
        owner: Some("A".into()),
    });
    cache.live = points();
    cache.owner = Some("B".into());
    let live = [11, 22, 33, 55];
    let a = [11, 22, 33, 44, 80];
    let b = [11, 22, 33, 55, 80];
    let hit = |source, position, preferred| {
        Some(Match {
            source,
            position,
            preferred,
        })
    };
    assert_eq!(
        cache.best(&live, &a, boundary, None),
        hit(Source::Stored(0, 1), 4, false)
    );
    assert_eq!(
        cache.best(&live, &b, boundary, Some("B")),
        hit(Source::Live(1), 4, true)
    );
    assert_eq!(
        cache.best(&live, &a, boundary, Some("B")),
        hit(Source::Stored(0, 1), 4, false)
    );
    let changed = [11, 22, 33, 77, 80];
    assert_eq!(
        cache.best(&live, &changed, boundary, Some("A")),
        hit(Source::Stored(0, 0), 3, true)
    );
    assert_eq!(cache.best(&live, &changed, [0, 2], Some("A")), None);
    assert_eq!(
        cache.best(&live, &a[..4], boundary, None).unwrap().position,
        3
    );
}

#[cfg(all(test, windows))]
#[test]
#[ignore = "requires the original GGUF shards and exclusive Ada GPU"]
fn ram_cache_switch_restores_the_same_continuation_as_cold_prefill() -> io::Result<()> {
    let shard = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let model = Arc::new(Model::open(shard("QWEN_SHARD1"), shard("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let mut session = Session::load_exact_fitted_server(model.clone(), &weights, 4096)?;
    const LIMIT: usize = 2 * GIB;
    let staging = prompt_cache::Staging::for_context(session.context.0.as_ptr(), LIMIT)?.unwrap();
    #[derive(PartialEq, Eq)]
    struct Frontier {
        state: Vec<u8>,
        history: Vec<u8>,
        tokens: Vec<u32>,
        adaptive: Vec<u8>,
        slots: Vec<i32>,
        witness: [u32; 6],
    }
    let frontier = |session: &Session<'_>, restored: bool| -> io::Result<Frontier> {
        let position = session.position();
        let ctx = session.context.0.as_ptr();
        let generation = session.generation.as_ref().unwrap();
        let mut state = staging.save(ctx, position)?;
        // checkpoint.cu stores QvDev words before routes after the cache payload.
        const CURSOR_WORDS: usize = 58;
        let start = state.len() - CURSOR_WORDS * size_of::<u32>();
        let cursor_word = |i: usize| {
            u32::from_le_bytes(
                state[start + i * 4..start + (i + 1) * 4]
                    .try_into()
                    .unwrap(),
            )
        };
        assert_eq!(cursor_word(0) as usize, position);
        let mut slots = vec![0i32; 40 * crate::runtime::plan::EXPERTS];
        let mut witness = [0; 6];
        status(
            unsafe {
                ffi::qw_slot_witness(ctx, slots.as_mut_ptr(), slots.len(), witness.as_mut_ptr())
            },
            "read published RAM checkpoint slots",
        )?;
        assert_eq!(cursor_word(36), witness[1]);
        assert_eq!(witness[1], session.budget()?.slot_generation);
        if restored {
            assert_eq!(
                (
                    cursor_word(1),
                    cursor_word(4),
                    cursor_word(5),
                    cursor_word(57)
                ),
                (1, 0, 0, 0)
            );
        }
        // Work IDs span requests, and restoring a frontier resets the in-flight miss count.
        state[start + 2 * 4..start + 4 * 4].fill(0);
        if position == 128 {
            state[start + 4 * 4..start + 5 * 4].fill(0);
        }
        let history = staging.save_history(ctx, position)?;
        let adaptive = generation
            .adapt
            .as_ref()
            .unwrap()
            .cache_anchor(ctx)?
            .encode();
        Ok(Frontier {
            state,
            history,
            tokens: generation.tokens.clone(),
            adaptive,
            slots,
            witness,
        })
    };
    let a = (100..228).collect::<Vec<u32>>();
    let b = (300..428).collect::<Vec<u32>>();
    let suffix = [18, 31, 42, 87];
    let predict = |session: &mut Session<'_>, mut next| -> io::Result<Vec<u32>> {
        let mut predicted = vec![next];
        for _ in 0..7 {
            next = session.step_greedy(next)?;
            predicted.push(next);
        }
        Ok(predicted)
    };
    session.with_active_workers(|session| {
        let mut expected = Vec::new();
        for (prefix, ids) in [
            (&a, [93, 129, 234, 134, 117, 136, 241, 139]),
            (&b, [395, 13, 220, 16, 15, 15, 15, 15]),
        ] {
            session.reset()?;
            assert_eq!(session.position(), 0);
            assert!(!session.ram_cache_active());
            session.prefill_prompt(prefix, || Ok(()))?;
            session.save_checkpoint()?;
            let anchor = frontier(session, false)?;
            let next = session.prefill_prompt_with_reuse(&suffix, true, || Ok(()))?;
            assert_eq!(session.position(), prefix.len() + suffix.len());
            let continued = frontier(session, false)?;
            assert_eq!(predict(session, next)?, ids);
            expected.push((anchor, continued, ids));
        }
        session.reset()?;
        session.configure_prompt_cache(LIMIT, true)?;
        assert!(session.ram_checkpoints_active());
        session.prefill_prompt(&a, || Ok(()))?;
        session.save_checkpoint()?;
        session.publish_ram_answer(Some("A"))?;
        session.park_ram_prompt()?;
        session.reset()?;
        session.prefill_prompt(&b, || Ok(()))?;
        session.save_checkpoint()?;
        session.publish_ram_answer(Some("B"))?;
        for (index, (prefix, owner)) in [(&a, None), (&b, Some("B"))].into_iter().enumerate() {
            let prompt = [prefix.as_slice(), &suffix].concat();
            assert_eq!(
                session.restore_ram_prompt(&prompt, [0; 2], owner)?,
                Some((prefix.len(), false, "ram"))
            );
            assert_eq!(session.position(), prefix.len());
            let (anchor, continued, ids) = &expected[index];
            assert!(&frontier(session, true)? == anchor, "restored RAM anchor differs for session {index}");
            let next = session.prefill_prompt_with_reuse(&suffix, true, || Ok(()))?;
            assert_eq!(session.position(), prompt.len());
            assert!(&frontier(session, false)? == continued, "RAM continuation state differs for session {index}");
            assert_eq!(predict(session, next)?, *ids);
            assert!(session.ram_cache_bytes() <= LIMIT);
            session.reset()?;
        }
        println!("RAM cache: 2 matched continuations, 16 predictions, 128 reused IDs per session, exact anchors and frontiers");
        Ok(())
    })
}

#[cfg(test)]
#[test]
#[ignore = "requires the pinned 128K tape, 64 GiB host and exclusive Ada GPU"]
fn full_ram_fixed() -> io::Result<()> {
    use sha2::{Digest, Sha256};

    let path = |name| std::path::PathBuf::from(std::env::var_os(name).expect(name));
    let model = Arc::new(Model::open(&path("QWEN_SHARD1"), &path("QWEN_SHARD2"))?);
    let weights = unsafe { model.map_weights()? };
    let tape: serde_json::Value = serde_json::from_slice(&std::fs::read(path("QWEN_TAPE"))?)?;
    let cold: Vec<u32> = serde_json::from_value(tape["cold"].clone())?;
    let targets: Vec<u32> = serde_json::from_value(tape["targets"].clone())?;
    assert_eq!(cold.len(), 126976);
    assert_eq!(targets.len(), 2048);
    let mut session = Session::load_exact_fitted_server(model.clone(), &weights, 131072)?;
    session.configure_prompt_cache(16 * GIB, true)?;
    let state_bytes = session
        .generation()?
        .ram_cache
        .as_ref()
        .unwrap()
        .staging
        .bytes();
    let prefill_for_fill = |session: &mut Session<'_>, ids: &[u32]| -> io::Result<()> {
        session.with_prefill_routes(|session| {
            for ids in ids.chunks(session.prefill_chunk_size()) {
                session.prefill_chunk(ids, false, |_, _| Ok(()))?;
            }
            Ok(())
        })
    };
    session.with_active_workers(|session| {
        prefill_for_fill(session, &cold)?;
        let available = |session: &Session<'_>| 16 * GIB - session.ram_cache_bytes();
        let charge = |position| prompt_cache::history_bytes(position) + position * size_of::<u32>()
            + state_bytes + (1 << 20);
        // These are complete checkpoints of identical token histories.
        // Reuse the GPU prefix to populate independent, valid RAM records.
        while available(session) >= charge(cold.len()) {
            let before = session.ram_cache_bytes();
            session.capture_ram_point(Kind::Answer)?;
            session.park_ram_prompt()?;
            if session.ram_cache_bytes() <= before {
                return Err(io::Error::other("could not fill the RAM budget on this host"));
            }
        }
        let mut low = 0;
        let mut high = cold.len() + 1;
        while high - low > 1 {
            let mid = (high + low) / 2;
            if charge(mid) <= available(session) {
                low = mid;
            } else {
                high = mid;
            }
        }
        let low = low / BATCH_PREFILL_MIN * BATCH_PREFILL_MIN;
        if low >= BATCH_PREFILL_MIN {
            session.reset()?;
            prefill_for_fill(session, &cold[..low])?;
            session.capture_ram_point(Kind::Answer)?;
            session.park_ram_prompt()?;
        }
        let cache_bytes = session.ram_cache_bytes();
        session.reset()?;
        let started = Instant::now();
        let first = session.prefill_prompt(&cold, || Ok(()))?;
        let prefill_s = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut predictions = Vec::with_capacity(targets.len());
        for id in targets {
            predictions.push(session.step_greedy(id)?);
        }
        let decode_s = started.elapsed().as_secs_f64();
        println!("gate_full_ram {}", serde_json::json!({
            "cache_bytes": cache_bytes,
            "cache_after_prefill": session.ram_cache_bytes(),
            "staging_bytes": state_bytes,
            "first": first, "prefill_s": prefill_s, "decode_s": decode_s,
            "predictions_sha256": format!("{:x}", Sha256::digest(serde_json::to_vec(&predictions)?)),
        }));
        assert_eq!(session.recovery_attempts()?, (0, 0));
        Ok(())
    })
}

#[test]
fn cancelled_point_requires_exact_next_request_and_headroom() {
    let ids = vec![42; 2048];
    let mut cache = policy_cache();
    cache.limit = 1 << 20;
    let stage = |cache: &mut RamCache| {
        cache.live.push(policy_point(ids.len(), Kind::Prompt));
        cache.retry = cache.detach_prompt(&ids, 0, (ids.len(), 17), [0; 2], Some("a".into()));
        cache.truncate(0);
    };
    assert!(
        cache
            .detach_prompt(&ids, 0, (ids.len(), 17), [0; 2], None)
            .is_none()
    );
    for edit in [0, ids.len() - 1] {
        stage(&mut cache);
        let mut changed = ids.clone();
        changed[edit] += 1;
        assert!(cache.take_retry(&changed, [0; 2], Some("a")).is_none());
        assert!(cache.take_retry(&ids, [0; 2], Some("a")).is_none());
    }
    for (owner, cuts) in [(None, [0; 2]), (Some("b"), [0; 2]), (Some("a"), [0, 1024])] {
        stage(&mut cache);
        assert!(cache.take_retry(&ids, cuts, owner).is_none());
    }
    stage(&mut cache);
    let retained = cache.bytes();
    assert!(retained > size_of_val(ids.as_slice()));
    let hit = cache.take_retry(&ids, [0; 2], Some("a")).unwrap();
    assert_eq!(hit.first, 17);
    assert!(cache.bytes() < retained);
    stage(&mut cache);
    cache.available = || FREE_FLOOR - 1;
    assert!(cache.take_retry(&ids, [0; 2], Some("a")).is_none());
    stage(&mut cache);
    assert!(cache.retry.is_none());
    cache.available = || FREE_FLOOR;
    cache.limit = retained - 1;
    stage(&mut cache);
    assert!(cache.retry.is_none());
    cache.limit = 1 << 20;
    cache.live.push(policy_point(ids.len(), Kind::Prompt));
    assert!(
        cache
            .detach_prompt(&ids, 512, (ids.len(), 17), [0; 2], None)
            .is_none()
    );
}

#[test]
fn retry_moves_only_matching_interval_and_yields_to_pressure() {
    let mut cache = policy_cache();
    cache.limit = 1 << 20;
    let ids = vec![1; 4096];
    let chunk = Kind::Chunk([0; 2]);
    for (position, kind) in [
        (256, chunk),
        (512, Kind::Answer),
        (1024, chunk),
        (2048, chunk),
        (4096, Kind::Prompt),
        (4128, Kind::Answer),
    ] {
        cache.live.push(policy_point(position, kind));
    }
    let before = cache.bytes();
    cache.retry = cache.detach_prompt(&ids, 512, (4096, 7), [0; 2], None);
    let retry = cache.retry.as_ref().unwrap();
    assert_eq!(
        retry.chunks.iter().map(|p| p.position).collect::<Vec<_>>(),
        [1024, 2048]
    );
    assert_eq!(
        cache.bytes(),
        before
            + retry.chunks.capacity() * size_of::<Point>()
            + retry.ids.capacity() * size_of::<u32>()
    );
    cache.truncate(512);
    cache.limit = cache.bytes() - 1;
    cache.relieve_pressure();
    assert!(cache.retry.is_none());
    assert_eq!(cache.live.len(), 2);
    assert_eq!(cache.live[1].position, 512);
}
