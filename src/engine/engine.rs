use super::{
    arena::{ExpertArena, REGISTER_CHUNK},
    cpu_pool::{CpuPool, ExpertSource, MappedJob, QvJob},
    ffi,
    placement::{FittedReference, Placement, pool},
    plan::{Plan, expert_planes},
};
use crate::gguf::MappedWeights;
use std::{ffi::c_void, io, ptr::NonNull};

#[path = "generation.rs"]
pub(super) mod generation;
use generation::Generation;
#[cfg(test)]
#[path = "tests/gates.rs"]
mod gates;
#[path = "phase_profile.rs"]
pub(super) mod phase_profile;
#[cfg(test)]
#[path = "tests/profile.rs"]
mod profile;
#[path = "route_log.rs"]
mod route_log;

const MIB: u64 = 1024 * 1024;
const COMPACT_GEOMETRY_BYTES: u64 = 6656 * MIB;
const PRIMARY_GEOMETRY_BYTES: u64 = 10_998_136_832;
// Stage 1 primary and lower bound for expansion at exactly 512K.
const LONG_GEOMETRY_BYTES: u64 = PRIMARY_GEOMETRY_BYTES + 4096 * MIB;
// WDDM can reduce the process budget after committing the arena.
const FIXED_GEOMETRY_WDDM_RESERVE: u64 = 384 * MIB;
const FIT_EXPERT_BUDGET: u32 = 1;
const QSA_BATCH: u32 = 16;
const PREFILL_NT: u32 = 64;
const PREFILL_CPU_TIME: u32 = 128;
const PREFILL_NT_SHIFT: u32 = 8;
const WINDOW_ROLLBACK: u32 = 1 << 14;
const DECODE_ONLY: u32 = 1 << 15;
const FITTED_HC0: u32 = 1 << 16;
const COMPACT: u32 = 1 << 17;
const FORCE_FALLBACK: u32 = 1 << 18;
const PREFILL_TRACE: u32 = 1 << 19;

fn prefill_trace_enabled() -> bool {
    std::env::var_os("QWENSTEIN_ENGINE_PREFILL_TRACE").is_some_and(|value| value == "1")
}

fn fixed_wddm_reserve(capacity: u32) -> u64 {
    if capacity == 4096 {
        // Leave room for the full bundled 4K placement in the primary tier.
        320 * MIB
    } else {
        FIXED_GEOMETRY_WDDM_RESERVE
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Geometry {
    Floating,
    Fixed,
    Fixed4K,
    Long { chunk_4k: bool },
    Expanded { ceiling: u64 },
    Compact,
    CompactFallback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AutoVram {
    Default,
    Disabled,
    Enabled,
}

// A 24 GB ceiling also bounds larger cards until the full-residency stage.
fn expanded_ceiling(capacity: u32, total: u64, mode: AutoVram) -> Option<u64> {
    if mode == AutoVram::Disabled || !matches!(capacity, 131_072 | 262_144 | 524_288) {
        return None;
    }
    // Explicit opt-in also covers intermediate and larger boards. Only the
    // nominal 16 and 24 GiB devices get the experimental default.
    const TOLERANCE: u64 = 256 * MIB;
    const SMALL: u64 = 16 * 1024 * MIB;
    const LARGE: u64 = 24 * 1024 * MIB;
    if total < SMALL - TOLERANCE
        || (mode == AutoVram::Default
            && total.abs_diff(SMALL) > TOLERANCE
            && total.abs_diff(LARGE) > TOLERANCE)
    {
        return None;
    }
    if total >= LARGE - TOLERANCE {
        Some(PRIMARY_GEOMETRY_BYTES + 12288 * MIB)
    } else if capacity != Session::LONG_CONTEXT {
        Some(LONG_GEOMETRY_BYTES)
    } else {
        None
    }
}

impl Geometry {
    fn check_long_context_device(total_bytes: u64) -> io::Result<()> {
        // Allow the same 256 MiB reporting variance as native device selection.
        if total_bytes < (16 * 1024 - 256) * MIB {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "experimental 512K requires a 16 GB or larger GPU (reported {} MiB). Use 262144 on 12 GB or 131072 on 8 GB",
                    total_bytes / MIB
                ),
            ));
        }
        Ok(())
    }

    fn select(
        fixed: bool,
        compact_device: bool,
        capacity: u32,
        value: Option<&std::ffi::OsStr>,
    ) -> io::Result<Self> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let policy = match value {
            Some(v) if v == "8gb" => Self::Compact,
            Some(v) if v == "8gb-fallback" => Self::CompactFallback,
            Some(v) if v == "fixed-4k" && !compact_device => Self::Fixed4K,
            Some(v) if v == "floating" && !compact_device => Self::Floating,
            Some(v) if v != "fixed" => {
                return Err(invalid(if compact_device {
                    "the 8 GB profile requires fixed, 8gb or 8gb-fallback geometry"
                } else {
                    "QWENSTEIN_ENGINE_GEOMETRY must be fixed, floating, fixed-4k, 8gb or 8gb-fallback"
                }));
            }
            _ if compact_device => Self::Compact,
            _ if fixed => Self::Fixed,
            _ => Self::Floating,
        };
        if policy.compact() && capacity > 131_072 {
            return Err(invalid(
                "the experimental 8 GB profile allows at most 131072 tokens including output",
            ));
        }
        if fixed && capacity == Session::LONG_CONTEXT {
            if policy == Self::Floating {
                return Err(invalid(
                    "experimental 512K requires fixed geometry. Unset QWENSTEIN_ENGINE_GEOMETRY",
                ));
            }
            return Ok(Self::Long {
                chunk_4k: policy == Self::Fixed4K,
            });
        }
        Ok(policy)
    }

    fn compact(self) -> bool {
        matches!(self, Self::Compact | Self::CompactFallback)
    }

    fn prefill_chunk(self, capacity: u32) -> u32 {
        if self.compact()
            || matches!(self, Self::Fixed4K | Self::Long { chunk_4k: true })
            || capacity < 8192
        {
            4096
        } else {
            8192
        }
    }

    fn admission(self, capacity: u32) -> Option<GeometryAdmission> {
        let (primary_free_bytes, wddm_reserve_bytes) = match self {
            Self::Floating => return None,
            Self::Expanded { ceiling } => (ceiling, FIXED_GEOMETRY_WDDM_RESERVE),
            Self::Long { .. } => (LONG_GEOMETRY_BYTES, FIXED_GEOMETRY_WDDM_RESERVE),
            Self::Fixed | Self::Fixed4K => (PRIMARY_GEOMETRY_BYTES, fixed_wddm_reserve(capacity)),
            Self::Compact | Self::CompactFallback => {
                (COMPACT_GEOMETRY_BYTES, FIXED_GEOMETRY_WDDM_RESERVE)
            }
        };
        Some(GeometryAdmission {
            policy: self,
            primary_free_bytes,
            legacy_primary: if capacity == Session::LONG_CONTEXT {
                LONG_GEOMETRY_BYTES
            } else {
                PRIMARY_GEOMETRY_BYTES
            },
            placement: None,
            ranking: None,
            initial_resident_bytes: 0,
            initial_resident_experts: 0,
            wddm_reserve_bytes,
            actual_free_bytes: 0,
            selected_free_bytes: 0,
        })
    }
}

fn warm_prefill_nt4(adapt: bool) -> io::Result<bool> {
    let enabled =
        std::env::var_os("QWENSTEIN_ENGINE_WARM_PREFILL_NT4").is_some_and(|value| value == "1");
    if enabled && (adapt || std::env::var_os("QWENSTEIN_ENGINE_PREFILL_NT").is_some()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "warm prefill NT=4 requires static placement and no explicit prefill NT",
        ));
    }
    Ok(enabled)
}

#[repr(C)]
pub(super) struct Config {
    capacity: u32,
    max_window: u32,
    prefill_chunk: u32,
    flags: u32,
    vram_reserve: u64,
}

#[repr(C)]
#[derive(Debug, Default)]
pub struct Budget {
    pub arena_bytes: u64,
    pub dense_bytes: u64,
    pub dense_alignment_bytes: u64,
    pub kv_bytes: u64,
    pub index_bytes: u64,
    pub gdn_bytes: u64,
    pub ple_bytes: u64,
    pub scratch_bytes: u64,
    pub checkpoint_bytes: u64,
    pub table_bytes: u64,
    pub expert_budget_bytes: u64,
    pub expert_bytes: u64,
    pub vram_free_bytes: u64,
    pub slots_per_pool: [u32; 3],
    pub slot_generation: u32,
}

struct GeometryAdmission {
    policy: Geometry,
    primary_free_bytes: u64,
    legacy_primary: u64,
    placement: Option<String>,
    ranking: Option<String>,
    initial_resident_bytes: u64,
    initial_resident_experts: usize,
    actual_free_bytes: u64,
    selected_free_bytes: u64,
    wddm_reserve_bytes: u64,
}

#[derive(Debug)]
struct FixedGeometryAdmissionError(String);

impl std::fmt::Display for FixedGeometryAdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FixedGeometryAdmissionError {}

// Resolve the fixed reference before reserving adaptive slots. The cache
// identifies that reference, while the startup log reports actual residency.
fn fit_placement(
    placement: &mut Placement,
    budget: u64,
    fitted: bool,
    geometry: Option<&mut GeometryAdmission>,
) -> io::Result<(usize, Option<FittedReference>)> {
    let mut plan = geometry.filter(|r| matches!(r.policy, Geometry::Expanded { .. }));
    if plan.as_deref().is_some_and(GeometryAdmission::expanded) {
        *placement = Placement::expanded_profile()?;
    }
    let slots = placement.pairs.len();
    placement.fit_expert_budget(budget)?;
    if let Some(receipt) = &mut plan {
        receipt.ranking = Some(placement.name.clone());
        receipt.placement = Some(placement.ordered_digest());
    }
    let reference = fitted
        .then(|| placement.reserve_from_fit(budget))
        .transpose()?;
    if let Some(receipt) = plan {
        receipt.initial_resident_experts = placement.pairs.len();
        receipt.initial_resident_bytes = placement.expert_bytes() - placement.spare_bytes();
    }
    Ok((slots, reference))
}

impl GeometryAdmission {
    fn expanded(&self) -> bool {
        matches!(self.policy, Geometry::Expanded { .. })
            && self.selected_free_bytes > self.legacy_primary
    }

    fn open_error(&self, error: io::Error) -> io::Error {
        io::Error::new(
            error.kind(),
            FixedGeometryAdmissionError(format!(
                "{error}. Fixed expert geometry: CUDA free={} B, primary={} B, fallback={} B, selected={} B",
                self.actual_free_bytes,
                self.primary_free_bytes,
                if matches!(self.policy, Geometry::Expanded { .. }) {
                    self.legacy_primary
                } else {
                    self.primary_free_bytes
                } - 512 * MIB,
                self.selected_free_bytes,
            )),
        )
    }

    fn log(&self) -> serde_json::Value {
        if matches!(self.policy, Geometry::Expanded { .. }) {
            let selected = self.selected_free_bytes;
            let highest = self.primary_free_bytes;
            let initial = self.actual_free_bytes.min(highest);
            let reason = if selected == highest {
                "primary-admitted"
            } else if initial >= selected + 512 * MIB {
                "arena-rejected"
            } else {
                "free-memory-below-floor"
            };
            return serde_json::json!({
                "mode":"fixed", "profile":"auto-vram", "version":1,
                "plan_id": format!("v1-{selected}"), "placement_sha256":self.placement,
                "ranking": self.ranking, "expanded":self.expanded(),
                "initial_resident_bytes":self.initial_resident_bytes,
                "initial_resident_experts":self.initial_resident_experts,
                "level": if selected==highest {"primary"} else {"fallback"},
                "reason":reason, "primary_free_bytes":highest,
                "wddm_reserve_bytes":self.wddm_reserve_bytes, "min_free_bytes":700*MIB,
                "first_forward_bytes":160*MIB,
                "selected_free_bytes":selected,"actual_free_bytes":self.actual_free_bytes,
            });
        }
        let primary = self.selected_free_bytes == self.primary_free_bytes;
        serde_json::json!({
            "mode": "fixed",
            "profile": match self.policy {
                Geometry::Compact | Geometry::CompactFallback => "8gb",
                Geometry::Long { .. } => "512k",
                _ => "standard",
            },
            "level": if primary { "primary" } else { "fallback" },
            "reason": if primary { "primary-admitted" }
                else if self.policy == Geometry::CompactFallback { "forced-fallback" }
                else if self.actual_free_bytes >= self.primary_free_bytes { "primary-arena-rejected" }
                else { "primary-free-memory-below-floor" },
            "primary_free_bytes": self.primary_free_bytes,
            "wddm_reserve_bytes": self.wddm_reserve_bytes,
            "selected_free_bytes": self.selected_free_bytes,
            "actual_free_bytes": self.actual_free_bytes,
        })
    }
}

struct Context(NonNull<c_void>, Option<GeometryAdmission>);

impl Context {
    fn open(capacity: u32) -> io::Result<Self> {
        Self::open_window(capacity, 1, false, false, None, false, Geometry::Floating)
    }

    fn open_window(
        capacity: u32,
        max_window: u32,
        rollback: bool,
        prefill: bool,
        expert_limit: Option<u64>,
        hc0: bool,
        policy: Geometry,
    ) -> io::Result<Self> {
        let mut flags = if capacity > 4096 || prefill {
            FIT_EXPERT_BUDGET
        } else {
            0
        };
        if !prefill {
            flags |= DECODE_ONLY;
        }
        if std::env::var_os("QWENSTEIN_ENGINE_QSA_BATCH").is_some_and(|value| value == "1") {
            flags |= QSA_BATCH;
        }
        if let Some(value) = std::env::var_os("QWENSTEIN_ENGINE_PREFILL_NT") {
            let nt: u32 = value
                .to_str()
                .and_then(|val| val.parse().ok())
                .filter(|value| matches!(value, 0 | 2 | 4 | 8 | 16))
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "prefill NT must be 0, 2, 4, 8 or 16",
                    )
                })?;
            flags |= PREFILL_NT | (nt << PREFILL_NT_SHIFT);
        }
        if std::env::var_os("QWENSTEIN_ENGINE_PREFILL_CPU_TIME").is_some_and(|value| value == "1") {
            flags |= PREFILL_CPU_TIME;
        }
        if prefill && prefill_trace_enabled() {
            flags |= PREFILL_TRACE;
        }
        if rollback {
            flags |= WINDOW_ROLLBACK;
        }
        if hc0 {
            flags |= FITTED_HC0;
        }
        if policy.compact() {
            flags |= COMPACT;
        }
        if policy == Geometry::CompactFallback {
            flags |= FORCE_FALLBACK;
        }
        let mut geometry = policy.admission(capacity);
        let geometry_reserve = geometry.as_ref().map_or(0, |g| g.wddm_reserve_bytes);
        let config = Config {
            capacity,
            max_window,
            prefill_chunk: if prefill {
                policy.prefill_chunk(capacity)
            } else {
                4096
            },
            flags,
            vram_reserve: (if prefill { 700 } else { 768 }) * MIB + geometry_reserve,
        };
        let mut ctx = std::ptr::null_mut();
        // The native owner reads the config and writes the handle before returning.
        let code = unsafe {
            match (&mut geometry, expert_limit) {
                (Some(receipt), None) if matches!(policy, Geometry::Expanded { .. }) => {
                    ffi::qw_open_expanded_v1(
                        &config,
                        receipt.primary_free_bytes,
                        &mut receipt.actual_free_bytes,
                        &mut receipt.selected_free_bytes,
                        &mut ctx,
                    )
                }
                (Some(receipt), None) => ffi::qw_open_fixed_geometry(
                    &config,
                    receipt.primary_free_bytes,
                    &mut receipt.actual_free_bytes,
                    &mut receipt.selected_free_bytes,
                    &mut ctx,
                ),
                (None, Some(bytes)) => ffi::qw_open_budgeted(&config, bytes, &mut ctx),
                (None, None) => ffi::qw_open(&config, &mut ctx),
                (Some(_), Some(_)) => unreachable!("fixed geometry or expert cap"),
            }
        };
        if let Err(error) = status(code, "open device arena") {
            if let Some(receipt) = &geometry {
                return Err(receipt.open_error(error));
            }
            return Err(error);
        }
        if let Some(receipt) = &geometry
            && !matches!(policy, Geometry::Expanded { .. })
        {
            eprintln!("fixed geometry {}", receipt.log());
        }
        Ok(Self(
            NonNull::new(ctx).ok_or_else(|| io::Error::other("qw_open returned no context"))?,
            geometry,
        ))
    }

    fn stats(&self) -> io::Result<Budget> {
        let mut budget = Budget::default();
        status(
            unsafe {
                ffi::qw_stats(
                    self.0.as_ptr(),
                    (&mut budget as *mut Budget).cast(),
                    size_of::<Budget>(),
                )
            },
            "query device budget",
        )?;
        Ok(budget)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ffi::qw_close(self.0.as_ptr()) };
    }
}

/// One device arena and the original mapped weights used by the session.
pub struct Session<'a> {
    pub(crate) live: Option<Box<super::telemetry::Live>>,
    pub(crate) initial_rows: [u64; 12],
    context: Context,
    plan: Plan<'a>,
    generation: Option<Generation>,
}

impl<'a> Session<'a> {
    pub(crate) const LONG_CONTEXT: u32 = 524_288;

    pub(crate) fn fixed_geometry_rejected(error: &io::Error) -> bool {
        error
            .get_ref()
            .is_some_and(|cause| cause.is::<FixedGeometryAdmissionError>())
    }

    #[cfg(test)]
    pub(crate) fn simulate_fixed_geometry_rejection() -> io::Error {
        Geometry::Fixed
            .admission(4096)
            .unwrap()
            .open_error(io::ErrorKind::OutOfMemory.into())
    }

    pub fn load_reference_layers(
        weights: &'a MappedWeights<'_>,
        capacity: u32,
    ) -> io::Result<Self> {
        Self::load_layers(
            Plan::read(weights)?,
            capacity,
            Context::open_window(capacity, 1, false, false, None, false, Geometry::Floating)?,
            None,
            &mut Placement::control(),
            None,
            None,
        )
        .map(|(session, _)| session)
    }

    fn load_layers(
        plan: Plan<'a>,
        capacity: u32,
        mut context: Context,
        arena: Option<&ExpertArena>,
        placement: &mut Placement,
        expert_limit: Option<u64>,
        fitted_hc0: Option<bool>,
    ) -> io::Result<(Self, Option<FittedReference>)> {
        let prefill = arena.is_some();
        let mut reference = None;
        if capacity > 4096 || prefill {
            let budget = context.stats()?;
            let profile_slots;
            (profile_slots, reference) = fit_placement(
                placement,
                budget.expert_budget_bytes,
                fitted_hc0.is_some(),
                context.1.as_mut(),
            )?;
            if let Some(requested) = expert_limit {
                eprintln!(
                    "profile arena: {}",
                    serde_json::json!({"requested_expert_bytes":requested, "expert_budget_bytes":budget.expert_budget_bytes,
                        "arena_bytes":budget.arena_bytes,"vram_free_bytes":budget.vram_free_bytes})
                );
            }
            eprintln!(
                "expert budget: {}",
                serde_json::json!({"capacity": capacity, "profile_slots": profile_slots,
                    "removed_slots": profile_slots - placement.pairs.len()})
            );
        }
        let ctx = context.0.as_ptr();
        // All host pointers borrow the immutable GGUF maps. Dense load fences its
        // copy stream, and publication or Context::drop fences any expert copies.
        status(
            unsafe { ffi::qw_load_dense(ctx, plan.dense.as_ptr(), plan.dense.len() as i32) },
            "load dense weights",
        )?;
        if let Some(arena) = arena {
            let host = arena.all_bytes();
            status(
                unsafe {
                    ffi::qw_expert_source(ctx, host.as_ptr().cast(), host.len(), REGISTER_CHUNK)
                },
                "attach registered expert arena",
            )?;
        }
        let mut limits = placement.spares.map(|count| count as i32);
        for &(layer, _) in &placement.pairs {
            limits[pool(layer)] += 1;
        }
        status(
            unsafe { ffi::qw_slots_configure(ctx, limits.as_ptr()) },
            "configure expert slot pools",
        )?;
        let mut initial_rows = [0; 12];
        let mut next = [0; 3];
        for &(layer, expert) in &placement.pairs {
            if (12..24).contains(&layer) && expert < 48 {
                initial_rows[layer - 12] |= 1u64 << expert;
            }
            let slot = &mut next[pool(layer)];
            let planes = match arena {
                Some(arena) => arena.planes(layer, expert),
                None => expert_planes(plan.experts[layer], expert),
            };
            let [gate, up, down] = planes.map(|part| part.as_ptr().cast());
            status(
                unsafe {
                    ffi::qw_slot_fill(ctx, layer as i32, expert as i32, *slot, gate, up, down)
                },
                "upload expert slot",
            )?;
            *slot += 1;
        }
        status(
            unsafe { ffi::qw_slot_table_publish(ctx) },
            "publish initial expert table",
        )?;
        Ok((
            Self {
                context,
                plan,
                initial_rows,
                live: None,
                generation: None,
            },
            reference,
        ))
    }

    pub(crate) fn geometry_receipt(&self) -> serde_json::Value {
        self.context.1.as_ref().map_or_else(
            || serde_json::json!({"mode": "floating"}),
            GeometryAdmission::log,
        )
    }

    #[cfg(windows)]
    pub(super) fn pci_bus_id(&self) -> Option<String> {
        let mut id = [0u8; 32];
        let status = unsafe {
            ffi::qw_device_pci_bus_id(
                self.context.0.as_ptr(),
                id.as_mut_ptr().cast(),
                id.len() as i32,
            )
        };
        if status != 0 {
            return None;
        }
        let id = std::ffi::CStr::from_bytes_until_nul(&id).ok()?;
        Some(id.to_str().ok()?.to_owned())
    }

    pub fn budget(&self) -> io::Result<Budget> {
        self.context.stats()
    }

    pub fn host_embeddings(&self) -> (&[u8], &[u8]) {
        (self.plan.embedding, self.plan.ple_embedding)
    }
}

pub(super) fn status(code: i32, action: &str) -> io::Result<()> {
    let kind = match code {
        0 => return Ok(()),
        2 => io::ErrorKind::OutOfMemory,
        _ => io::ErrorKind::Other,
    };
    Err(io::Error::new(
        kind,
        format!("{action}: backend status {code}"),
    ))
}

pub(super) fn measure_doorbell() -> io::Result<Vec<u64>> {
    use std::sync::Arc;
    let mapped;
    let pool;
    let context = Context::open(4096)?;
    mapped = MappedJob::allocate()?;
    let ctx = context.0.as_ptr();
    status(
        unsafe { ffi::qw_set_doorbells(ctx, mapped.pointer(), size_of::<QvJob>()) },
        "attach mapped job",
    )?;
    pool = CpuPool::start_with_source(Arc::clone(&mapped), ExpertSource::Synthetic)?;
    pool.activate();
    let mut readings = vec![0; 10_000];
    status(
        unsafe { ffi::qw_doorbell_probe(ctx, 1024, readings.as_mut_ptr()) },
        "warm mapped doorbell",
    )?;
    status(
        unsafe { ffi::qw_doorbell_probe(ctx, readings.len() as i32, readings.as_mut_ptr()) },
        "measure mapped doorbell",
    )?;
    pool.idle();
    Ok(readings)
}

#[cfg(test)]
#[path = "tests/c2_tests.rs"]
mod c2_tests;

#[cfg(test)]
#[path = "tests/c3_tests.rs"]
mod c3_tests;

#[cfg(test)]
#[path = "tests/c4_tests.rs"]
mod c4_tests;

#[cfg(test)]
#[path = "tests/c5_tests.rs"]
mod c5_tests;

#[cfg(test)]
#[path = "tests/c6_tests.rs"]
mod c6_tests;

#[cfg(test)]
#[path = "tests/c7_tests.rs"]
mod c7_tests;

#[cfg(test)]
#[path = "tests/c8_tests.rs"]
mod c8_tests;

#[cfg(test)]
#[path = "tests/test_ops.rs"]
mod test_ops;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Model;
    use std::{hint::black_box, time::Instant};

    #[test]
    fn auto_vram_default_and_overrides() {
        use AutoVram::{Default, Disabled, Enabled};

        for capacity in [131_072, 262_144, 524_288] {
            let choose = |total, mode| expanded_ceiling(capacity, total, mode);
            for gib in [16, 24] {
                let nominal = gib * 1024 * MIB;
                let low = nominal - 256 * MIB;
                let high = nominal + 256 * MIB;
                let expected = if gib == 24 {
                    Some(PRIMARY_GEOMETRY_BYTES + 12288 * MIB)
                } else {
                    (capacity != 524_288).then_some(LONG_GEOMETRY_BYTES)
                };
                for total in [low, nominal, high] {
                    assert_eq!(choose(total, Default), expected);
                    assert_eq!(choose(total, Enabled), expected);
                    assert_eq!(choose(total, Disabled), None);
                }
                for total in [low - 1, high + 1] {
                    assert_eq!(choose(total, Default), None);
                }
                for adjacent in [capacity - 1, capacity + 1] {
                    assert_eq!(expanded_ceiling(adjacent, nominal, Default), None);
                }
            }
            for gib in [8, 10, 12, 20, 32, 48] {
                let total = gib * 1024 * MIB;
                assert_eq!(choose(total, Default), None);
                assert_eq!(choose(total, Disabled), None);
                assert_eq!(
                    choose(total, Enabled).is_some(),
                    gib >= 24 || (gib >= 16 && capacity != 524_288)
                );
            }
        }
    }

    #[test]
    fn expanded_v1_policy_and_cache() {
        let base = PRIMARY_GEOMETRY_BYTES;
        let top = base + 12 * 1024 * MIB;
        for capacity in [131_072, 262_144, 524_288] {
            let legacy = if capacity == 524_288 {
                LONG_GEOMETRY_BYTES
            } else {
                base
            };
            let choose = |bytes| expanded_ceiling(capacity, bytes, AutoVram::Enabled);
            for total in [8192 * MIB, 12288 * MIB, 16128 * MIB - 1] {
                assert_eq!(choose(total), None);
            }
            assert_eq!(
                choose(16128 * MIB),
                (capacity != 524_288).then_some(LONG_GEOMETRY_BYTES)
            );
            assert_eq!(choose(24320 * MIB - 1), choose(16128 * MIB));
            assert_eq!(choose(24320 * MIB), Some(top));
            assert_eq!(choose(u64::MAX), Some(top));
            let mut receipt = Geometry::Expanded { ceiling: top }
                .admission(capacity)
                .unwrap();
            let mut previous = [u32::MAX; 3];
            let mut selected = top;
            loop {
                receipt.actual_free_bytes = selected + 17;
                receipt.selected_free_bytes = selected;
                let budget =
                    5_475_993_344 + selected - base - u64::from(capacity - 131_072) * 11_528;
                let mut profile = Placement::bundled_profile().unwrap();
                let (_, reference) =
                    fit_placement(&mut profile, budget, true, Some(&mut receipt)).unwrap();
                let reference = reference.unwrap();
                let used = profile.expert_bytes();
                assert_eq!(profile.spares, [8, 16, 8]);
                assert_eq!(receipt.initial_resident_bytes + profile.spare_bytes(), used);
                assert!(budget >= 2688 * MIB && used <= budget && budget - used < 2301952);
                for (new, old) in reference.counts.into_iter().zip(previous) {
                    assert!(new <= old);
                }
                previous = reference.counts;
                assert!(receipt.placement.is_some());
                let log = receipt.log();
                assert_eq!(log["expanded"], selected > legacy);
                assert_eq!(
                    log["ranking"],
                    if selected > legacy {
                        "embedded:expanded-v1.qprof"
                    } else {
                        "default.qprof"
                    }
                );
                assert_eq!(
                    log["initial_resident_experts"],
                    reference.counts.iter().sum::<u32>() - 32
                );
                receipt.actual_free_bytes += 1024 * MIB;
                assert_eq!(log["plan_id"], receipt.log()["plan_id"]);
                if selected == legacy - 512 * MIB {
                    break;
                }
                selected -= 512 * MIB;
                assert_ne!(log["plan_id"], {
                    receipt.selected_free_bytes = selected;
                    receipt.log()["plan_id"].clone()
                });
            }
        }
        for cap in [4096, 131071, 131073, 262143, 262145, 524287, 524289] {
            assert_eq!(expanded_ceiling(cap, u64::MAX, AutoVram::Enabled), None);
        }
    }

    #[test]
    fn geometry_policy() {
        use std::ffi::OsStr;

        let select = |small, value: Option<&str>, capacity| {
            Geometry::select(true, small, capacity, value.map(OsStr::new))
        };
        assert_eq!(select(false, None, 262144).unwrap(), Geometry::Fixed);
        assert_eq!(select(false, Some("fixed"), 4096).unwrap(), Geometry::Fixed);
        assert_eq!(
            select(false, Some("floating"), 65536).unwrap(),
            Geometry::Floating
        );
        assert_eq!(
            select(false, Some("invalid"), 4096).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(select(true, None, 65536).unwrap(), Geometry::Compact);
        assert_eq!(
            select(true, Some("fixed"), 4096).unwrap(),
            Geometry::Compact
        );
        assert_eq!(
            select(false, Some("8gb"), 65536).unwrap(),
            Geometry::Compact
        );
        let fallback = select(false, Some("8gb-fallback"), 65536).unwrap();
        assert_eq!(fallback, Geometry::CompactFallback);
        assert_eq!(fallback.prefill_chunk(65536), 4096);
        let mut forced = fallback.admission(65536).unwrap();
        forced.actual_free_bytes = 11000 * MIB;
        forced.selected_free_bytes = 6144 * MIB;
        assert_eq!(forced.log()["reason"], "forced-fallback");
        let control = select(false, Some("fixed-4k"), 65536).unwrap();
        assert_eq!(control.prefill_chunk(65536), 4096);
        assert_eq!(
            control.admission(65536).unwrap().primary_free_bytes,
            PRIMARY_GEOMETRY_BYTES
        );
        assert!(select(true, Some("fixed-4k"), 65536).is_err());
        assert!(select(true, Some("floating"), 65536).is_err());
        assert_eq!(select(true, None, 131_072).unwrap(), Geometry::Compact);
        assert_eq!(
            select(false, Some("8gb"), 131_072).unwrap(),
            Geometry::Compact
        );
        assert!(select(true, None, 131_073).is_err());
        assert!(select(false, Some("8gb-fallback"), 131_073).is_err());
        assert_eq!(
            Geometry::select(false, false, 524288, None).unwrap(),
            Geometry::Floating
        );
        assert!(Geometry::select(false, true, 524288, None).is_err());
    }

    #[test]
    fn long_context_geometry() -> io::Result<()> {
        let capacity = 524_288;
        for total in [8192 * MIB, 12288 * MIB, 16128 * MIB - 1] {
            assert_eq!(
                Geometry::check_long_context_device(total)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::Unsupported
            );
        }
        for total in [16128, 16384, 24576, 32768] {
            Geometry::check_long_context_device(total * MIB)?;
        }
        let select = |value: Option<&str>| {
            Geometry::select(true, false, capacity, value.map(std::ffi::OsStr::new))
        };
        let policy = select(None)?;
        assert_eq!(select(Some("fixed"))?, policy);
        assert_eq!(policy.prefill_chunk(capacity), 8192);
        assert_eq!(select(Some("fixed-4k"))?.prefill_chunk(capacity), 4096);
        let mut receipt = policy.admission(capacity).unwrap();
        assert_eq!(receipt.primary_free_bytes, 15_293_104_128);
        assert_eq!(receipt.wddm_reserve_bytes, 384 * MIB);
        assert_eq!(
            select(Some("fixed-4k"))?
                .admission(capacity)
                .unwrap()
                .primary_free_bytes,
            receipt.primary_free_bytes
        );
        for setting in ["floating", "8gb", "8gb-fallback"] {
            assert!(select(Some(setting)).is_err());
        }
        // The diagnostic loader retains the ordinary 4K override at this capacity.
        assert_eq!(
            Geometry::select(
                false,
                false,
                capacity,
                Some(std::ffi::OsStr::new("fixed-4k"))
            )?,
            Geometry::Fixed4K
        );
        // Linear estimate from the 128K control. Actual slot counts depend on the
        // native layout and are not hardware acceptance criteria.
        for (level, free, expected) in [
            ("primary", 15_293_104_128, [551, 1576, 535]),
            ("fallback", 14_756_233_216, [484, 1410, 492]),
        ] {
            receipt.actual_free_bytes = free;
            receipt.selected_free_bytes = free;
            assert_eq!(receipt.log()["level"], level);
            assert_eq!(receipt.log()["profile"], "512k");
            let budget = 5_475_993_344 + (free - PRIMARY_GEOMETRY_BYTES)
                - u64::from(capacity - 131_072) * 11_528;
            assert!(budget >= 2688 * MIB);
            let mut placement = Placement::bundled_profile()?;
            placement.fit_expert_budget(budget)?;
            assert_eq!(placement.reserve_from_fit(budget)?.counts, expected);
            assert_eq!(placement.spares, [8, 16, 8]);
            assert!(!placement.counts().contains(&0));
        }
        Ok(())
    }

    #[test]
    fn compact_geometry_preserves_prefill_and_adaptive_slots() -> io::Result<()> {
        for (capacity, level, free, lease, expected) in [
            (65_536, "primary", 6656, 1536, [206, 674, 240]),
            (65_536, "fallback", 6144, 1536, [157, 526, 168]),
            (131_072, "primary", 6656, 1328, [134, 461, 145]),
            (131_072, "fallback", 6144, 768, [76, 301, 90]),
        ] {
            // Prepare for the largest chunk before CUDA selects the final budget.
            assert_eq!(Geometry::Compact.prefill_chunk(capacity), 4096);
            assert_eq!(Geometry::Fixed.prefill_chunk(capacity), 8192);
            let mut receipt = Geometry::Compact.admission(capacity).unwrap();
            assert_eq!(receipt.primary_free_bytes, 6656 * MIB);
            assert_eq!(receipt.wddm_reserve_bytes, 384 * MIB);
            receipt.actual_free_bytes = free * MIB;
            receipt.selected_free_bytes = free * MIB;
            assert_eq!(receipt.log()["level"], level);
            assert_eq!(receipt.log()["profile"], "8gb");
            // Same fixed layout as the 128K control, minus unused token rows.
            let budget = 5_475_993_344 + u64::from(131_072 - capacity) * 11_528 + free * MIB
                - PRIMARY_GEOMETRY_BYTES;
            assert!((lease * MIB..2688 * MIB).contains(&budget));
            let mut placement = Placement::bundled_profile()?;
            placement.fit_expert_budget(budget)?;
            assert_eq!(placement.reserve_from_fit(budget)?.counts, expected);
            assert_eq!(placement.spares, [8, 16, 8]);
            assert!(!placement.counts().contains(&0));
        }
        Ok(())
    }

    #[test]
    fn fixed_expert_pools_shrink_with_capacity_at_each_tier() -> io::Result<()> {
        // Aligned capacities in the native layout cost 11,528 B/ID in KV,
        // index and scratch. Anchor the sizing inputs to the 2.13 fixed 128K
        // tape. At 4K the native allocator omits the 160 MiB first-forward
        // reserve, and caps the budget at the native expert-arena maximum.
        const EXPERT_CAP: i64 = 7_163_871_232;
        let cases = [
            4096, 8192, 32_768, 65_536, 100_000, 131_072, 196_608, 262_144,
        ];
        for fallback in [false, true] {
            let mut previous = [u32::MAX; 3];
            for capacity in cases {
                let wddm_saving = FIXED_GEOMETRY_WDDM_RESERVE - fixed_wddm_reserve(capacity);
                let forward_saving = if capacity == 4096 { 160 * MIB } else { 0 };
                let tier_reduction = if fallback { 512 * MIB } else { 0 };
                let budget = 5_475_993_344
                    + (131_072 - i64::from(capacity)) * 11_528
                    + wddm_saving as i64
                    + forward_saving as i64
                    - tier_reduction as i64;
                let budget = budget.min(EXPERT_CAP) as u64;
                let mut placement = Placement::bundled_profile()?;
                placement.fit_expert_budget(budget)?;
                let pools = placement.reserve_from_fit(budget)?.counts;
                assert!(
                    pools
                        .into_iter()
                        .zip(previous)
                        .all(|(pool, prev)| pool <= prev),
                    "capacity {capacity}, fallback {fallback}: {pools:?} after {previous:?}"
                );
                let anchor = match (fallback, capacity) {
                    (false, 4096) => Some([782, 2130, 730]),
                    (false, 131_072) => Some([581, 1644, 558]),
                    (false, 262_144) => Some([392, 1194, 424]),
                    (true, 131_072) => Some([514, 1479, 514]),
                    (true, 262_144) => Some([326, 1045, 366]),
                    _ => None,
                };
                if let Some(anchor) = anchor {
                    assert_eq!(pools, anchor, "capacity {capacity}, fallback {fallback}");
                }
                previous = pools;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the original GGUF shards and exclusive RTX Ada device"]
    fn load_budget() {
        let initial = super::super::device_info().unwrap()["vram_free_mib"]
            .as_u64()
            .unwrap();
        for _ in 0..10 {
            drop(Context::open(4096).unwrap());
            let free = super::super::device_info().unwrap()["vram_free_mib"]
                .as_u64()
                .unwrap();
            assert!(
                initial.abs_diff(free) <= 16,
                "initial {initial} MiB, now {free} MiB"
            );
        }

        let shard = |key| std::env::var_os(key).unwrap_or_else(|| panic!("set {key}"));
        let model = Model::open(shard("QWEN_SHARD1"), shard("QWEN_SHARD2")).unwrap();
        let weights = unsafe { model.map_weights().unwrap() };
        let plan = Plan::read(&weights).unwrap();
        for tensor in &plan.dense {
            // The plan supplies valid, immutable ranges within the retained maps.
            let data = unsafe {
                std::slice::from_raw_parts(tensor.host.cast::<u8>(), tensor.bytes as usize)
            };
            warm(data);
        }
        let mut expert_bytes = 0;
        for planes in &plan.experts[..crate::runtime::placement::CONTROL_LAYERS] {
            for plane in planes {
                expert_bytes += plane.len() as u64;
                warm(plane);
            }
        }

        let start = Instant::now();
        let session = Session::load_reference_layers(&weights, 4096).unwrap();
        let load = start.elapsed().as_secs_f64();
        let b = session.budget().unwrap();
        let dense_bytes: u64 = plan.dense.iter().map(|tensor| tensor.bytes).sum();
        assert_eq!(b.dense_bytes, dense_bytes);
        assert_eq!(b.expert_bytes, expert_bytes);
        assert_eq!(b.slots_per_pool, [2048, 1792, 0]);
        assert_eq!(b.slot_generation, 1);
        assert_eq!(
            b.arena_bytes,
            b.dense_bytes
                + b.dense_alignment_bytes
                + b.kv_bytes
                + b.index_bytes
                + b.gdn_bytes
                + b.ple_bytes
                + b.scratch_bytes
                + b.checkpoint_bytes
                + b.table_bytes
                + b.expert_budget_bytes
        );
        assert!(b.dense_alignment_bytes <= MIB);
        let (embedding, ple) = session.host_embeddings();
        assert_eq!(embedding.len(), 349634560);
        assert_eq!(ple.len(), 11520258048);
        println!(
            "load_s={load:.6} free_mib={} ten_reopens_initial_mib={initial} {b:?}",
            b.vram_free_bytes / MIB
        );
        assert!(load <= 30.0 && b.vram_free_bytes >= 700 * MIB);
        drop(session);
        let free = super::super::device_info().unwrap()["vram_free_mib"]
            .as_u64()
            .unwrap();
        assert!(
            initial.abs_diff(free) <= 16,
            "initial {initial} MiB, final {free} MiB"
        );
    }

    fn warm(data: &[u8]) {
        for &byte in data.iter().step_by(4096) {
            black_box(byte);
        }
    }
}
