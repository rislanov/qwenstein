//! Placement within one Windows processor group. Only the probe uses Win32.
use std::{io, num::NonZeroUsize, sync::OnceLock};

pub fn worker_limit(value: &str) -> io::Result<Option<NonZeroUsize>> {
    match value {
        "auto" => Ok(None),
        _ => value.parse().map(Some).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "--cpu-workers expects auto or a positive integer",
            )
        }),
    }
}

pub struct CpuPlan {
    limit: Option<NonZeroUsize>,
    pub group: u16,
    pub workers: Vec<u8>,
    pub host: u8,
}

impl CpuPlan {
    pub fn configure(
        slot: &OnceLock<Self>,
        limit: Option<NonZeroUsize>,
        detect: impl FnOnce(Option<NonZeroUsize>) -> io::Result<Self>,
    ) -> io::Result<&Self> {
        let plan = match slot.get() {
            Some(plan) => plan,
            None => {
                let candidate = detect(limit)?;
                slot.get_or_init(|| candidate)
            }
        };
        if plan.limit != limit {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "CPU placement already configured with a different worker limit",
            ));
        }
        Ok(plan)
    }
}

// Indexed by group-relative logical processor number, including SMT siblings.
pub struct Topology {
    pub group: u16,
    pub allowed: u64,
    pub core: [u8; 64],
    pub class: [u8; 64],
}

impl Default for Topology {
    fn default() -> Self {
        Self {
            group: 0,
            allowed: 0,
            core: [0; 64],
            class: [0; 64],
        }
    }
}

impl Topology {
    pub fn plan(&self, cap: Option<NonZeroUsize>) -> io::Result<CpuPlan> {
        let mut available: Vec<u8> = (0..64)
            .filter(|id| self.allowed & (1u64 << id) != 0)
            .collect();
        if available.len() < 2 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "CPU pool needs at least two available logical processors in group {} (found {})",
                    self.group,
                    available.len()
                ),
            ));
        }
        let core = |id: u8| self.core[id as usize];
        let class = |id: u8| self.class[id as usize];
        available.sort_unstable_by_key(|&id| (core(id), id));
        let fastest = available.iter().copied().map(class).max().unwrap();
        let mut workers: Vec<_> = available
            .iter()
            .copied()
            .filter(|&id| class(id) == fastest)
            .collect();
        workers.dedup_by_key(|id| core(*id));
        // A high-priority polling worker must never occupy the host's last LP.
        let limit = cap.map_or(usize::MAX, NonZeroUsize::get);
        workers.truncate(limit.min(available.len() - 1));
        let host = available
            .into_iter()
            .filter(|id| !workers.contains(id))
            .min_by_key(|&id| {
                let shared = workers.iter().any(|&worker| core(worker) == core(id));
                // Prefer a slower core, then a free fast core, then an SMT sibling.
                (shared, class(id), id == 0, core(id), id)
            })
            .unwrap();
        Ok(CpuPlan {
            limit: cap,
            group: self.group,
            workers,
            host,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(cores: &[(u8, u8)], mask: u64, cap: Option<usize>) -> CpuPlan {
        let mut topology = Topology::default();
        for (id, &(core, class)) in cores.iter().enumerate() {
            topology.core[id] = core;
            topology.class[id] = class;
            topology.allowed |= mask & (1 << id);
        }
        topology
            .plan(cap.map(|n| NonZeroUsize::new(n).unwrap()))
            .unwrap()
    }

    #[test]
    fn hybrid_keeps_fast_cores_and_prefers_a_spare_slow_core() {
        // The 14600KF layout, then progressively smaller process masks.
        let mut cpus: Vec<_> = (0..12).map(|i| (i / 2, 1)).collect();
        cpus.extend((6..14).map(|i| (i, 0)));
        for e in [1, 4, 8] {
            let p = plan(&cpus, (1 << (12 + e)) - 1, None);
            assert_eq!(p.workers, [0, 2, 4, 6, 8, 10]);
            assert_eq!(p.host, 12);
        }
        let p = plan(&cpus, u64::MAX, Some(2));
        assert_eq!(p.workers, [0, 2]);
        assert_eq!(p.host, 12);
    }

    #[test]
    fn homogeneous_cores_use_smt_or_reserve_a_core() {
        let cpus: Vec<_> = (0..32).map(|i| (i / 2, 0)).collect();
        let p = plan(&cpus, u64::MAX, None);
        assert_eq!(p.workers, (0..32).step_by(2).collect::<Vec<_>>());
        assert_eq!(p.host, 1);
        let p = plan(&cpus, 0b1111, Some(1));
        assert_eq!((p.workers, p.host), (vec![0], 2));
        let p = plan(&cpus, 0b1010101, Some(99));
        assert_eq!((p.workers, p.host), (vec![0, 2, 4], 6));
        let p = plan(&cpus, 3, None);
        assert_eq!((p.workers, p.host), (vec![0], 1));
    }

    #[test]
    fn affinity_precedes_core_and_class_selection() {
        let cpus = [(4, 0), (2, 2), (2, 2), (1, 1), (0, 1)];
        let p = plan(&cpus, 0b00101, None);
        assert_eq!((p.workers, p.host), (vec![2], 0));
        let p = plan(&cpus, 0b11001, None);
        assert_eq!((p.workers, p.host), (vec![4, 3], 0));
        for mask in [0, 1, 1 << 63] {
            assert!(
                Topology {
                    allowed: mask,
                    ..Default::default()
                }
                .plan(None)
                .is_err()
            );
        }
        let cpus: Vec<_> = (0..64).map(|i| (i, 0)).collect();
        let p = plan(&cpus, u64::MAX, None);
        assert_eq!((p.workers.len(), p.host), (63, 63));
    }

    #[test]
    fn repeated_configuration_preserves_the_plan_and_rejects_conflicting_limits() {
        let slot = OnceLock::new();
        let cap = NonZeroUsize::new(1);
        let first = CpuPlan::configure(&slot, cap, |limit| {
            Topology {
                group: 2,
                allowed: 3,
                ..Default::default()
            }
            .plan(limit)
        })
        .unwrap();
        let again = CpuPlan::configure(&slot, cap, |_| panic!("re-probed topology")).unwrap();
        assert!(std::ptr::eq(first, again));
        assert_eq!(again.group, 2);
        assert!(CpuPlan::configure(&slot, None, |_| unreachable!()).is_err());
    }

    #[test]
    fn worker_limit_accepts_auto_or_a_positive_integer() {
        assert_eq!(worker_limit("auto").unwrap(), None);
        assert_eq!(worker_limit("4").unwrap(), NonZeroUsize::new(4));
        for value in ["", "0", "-1", "4.5", " 2", "18446744073709551616"] {
            assert!(worker_limit(value).is_err());
        }
    }
}
