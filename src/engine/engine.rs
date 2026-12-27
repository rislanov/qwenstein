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
#[path = "route_log.rs"]
mod route_log;

const MIB: u64 = 1024 * 1024;
const PRIMARY_GEOMETRY_BYTES: u64 = 10_998_136_832;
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

fn fixed_wddm_reserve(capacity: u32) -> u64 {
    if capacity == 4096 {
        // Leave room for the full bundled 4K placement in the primary tier.
        320 * MIB
    } else {
        FIXED_GEOMETRY_WDDM_RESERVE
    }
}

fn geometry_is_fixed(value: Option<&std::ffi::OsStr>) -> io::Result<bool> {
    match value {
        None => Ok(true),
        Some(value) if value == "fixed" => Ok(true),
        Some(value) if value == "floating" => Ok(false),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "QWENSTEIN_ENGINE_GEOMETRY must be fixed or floating",
        )),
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

#[derive(Default)]
struct GeometryAdmission {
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

impl GeometryAdmission {
    fn open_error(&self, error: io::Error) -> io::Error {
        io::Error::new(
            error.kind(),
            FixedGeometryAdmissionError(format!(
                "{error}. Fixed expert geometry: CUDA free={} B, primary={} B, fallback={} B, selected={} B",
                self.actual_free_bytes,
                PRIMARY_GEOMETRY_BYTES,
                PRIMARY_GEOMETRY_BYTES - 512 * MIB,
                self.selected_free_bytes,
            )),
        )
    }

    fn log(&self) -> serde_json::Value {
        let primary = self.selected_free_bytes == PRIMARY_GEOMETRY_BYTES;
        serde_json::json!({
            "mode": "fixed",
            "level": if primary { "primary" } else { "fallback" },
            "reason": if primary { "primary-admitted" }
                else if self.actual_free_bytes >= PRIMARY_GEOMETRY_BYTES { "primary-arena-rejected" }
                else { "primary-free-memory-below-floor" },
            "primary_free_bytes": PRIMARY_GEOMETRY_BYTES,
            "wddm_reserve_bytes": self.wddm_reserve_bytes,
            "selected_free_bytes": self.selected_free_bytes,
            "actual_free_bytes": self.actual_free_bytes,
        })
    }
}

struct Context(NonNull<c_void>, Option<GeometryAdmission>);

impl Context {
    fn open(capacity: u32) -> io::Result<Self> {
        Self::open_window(capacity, 1, false, false, None, false, false)
    }

    fn open_window(
        capacity: u32,
        max_window: u32,
        rollback: bool,
        prefill: bool,
        expert_limit: Option<u64>,
        hc0: bool,
        fixed_geometry: bool,
    ) -> io::Result<Self> {
        let fixed_geometry = fixed_geometry
            && geometry_is_fixed(std::env::var_os("QWENSTEIN_ENGINE_GEOMETRY").as_deref())?;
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
        if rollback {
            flags |= WINDOW_ROLLBACK;
        }
        if hc0 {
            flags |= FITTED_HC0;
        }
        let geometry_reserve = if fixed_geometry {
            fixed_wddm_reserve(capacity)
        } else {
            0
        };
        let config = Config {
            capacity,
            max_window,
            prefill_chunk: if prefill && capacity >= 8192 {
                8192
            } else {
                4096
            },
            flags,
            vram_reserve: (if prefill { 700 } else { 768 }) * MIB + geometry_reserve,
        };
        let mut ctx = std::ptr::null_mut();
        let mut geometry = fixed_geometry.then_some(GeometryAdmission {
            wddm_reserve_bytes: geometry_reserve,
            ..GeometryAdmission::default()
        });
        // The native owner reads the config and writes the handle before returning.
        let code = unsafe {
            match (&mut geometry, expert_limit) {
                (Some(receipt), None) => ffi::qw_open_fixed_geometry(
                    &config,
                    PRIMARY_GEOMETRY_BYTES,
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
        if let Some(receipt) = &geometry {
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
    pub(crate) fn fixed_geometry_rejected(error: &io::Error) -> bool {
        error
            .get_ref()
            .is_some_and(|cause| cause.is::<FixedGeometryAdmissionError>())
    }

    #[cfg(test)]
    pub(crate) fn simulate_fixed_geometry_rejection() -> io::Error {
        GeometryAdmission::default().open_error(io::ErrorKind::OutOfMemory.into())
    }

    pub fn load_reference_layers(
        weights: &'a MappedWeights<'_>,
        capacity: u32,
    ) -> io::Result<Self> {
        Self::load_layers(
            Plan::read(weights)?,
            capacity,
            1,
            false,
            None,
            &mut Placement::control(),
            None,
            None,
            false,
        )
        .map(|(session, _)| session)
    }

    fn load_layers(
        plan: Plan<'a>,
        capacity: u32,
        max_window: u32,
        rollback: bool,
        arena: Option<&ExpertArena>,
        placement: &mut Placement,
        expert_limit: Option<u64>,
        fitted_hc0: Option<bool>,
        fixed_geometry: bool,
    ) -> io::Result<(Self, Option<FittedReference>)> {
        let prefill = arena.is_some();
        let context = Context::open_window(
            capacity,
            max_window,
            rollback,
            prefill,
            expert_limit,
            fitted_hc0.unwrap_or(false),
            fixed_geometry,
        )?;
        let mut reference = None;
        if capacity > 4096 || prefill {
            let profile_slots = placement.pairs.len();
            let budget = context.stats()?;
            placement.fit_expert_budget(budget.expert_budget_bytes)?;
            if fitted_hc0.is_some() {
                reference = Some(placement.reserve_from_fit(budget.expert_budget_bytes)?);
            }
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
    fn geometry_policy() {
        use std::ffi::OsStr;

        assert!(geometry_is_fixed(None).unwrap());
        assert!(geometry_is_fixed(Some(OsStr::new("fixed"))).unwrap());
        assert!(!geometry_is_fixed(Some(OsStr::new("floating"))).unwrap());
        assert_eq!(
            geometry_is_fixed(Some(OsStr::new("invalid")))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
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
