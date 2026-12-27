use std::{
    collections::VecDeque,
    ptr,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

const HISTORY: usize = 64;

#[repr(C)]
pub(super) struct JobClock {
    published_ns: u64,
    timeout_ns: u64,
    cpu_seen_ns: u64,
    cpu_seen_at_timeout_ns: u64,
}

#[derive(Clone, Copy)]
pub(super) struct JobReceipt {
    pub phase: &'static str,
    pub generation: u32,
    pub layer: u32,
    pub rows: u32,
    pub misses: u32,
    pub workers: u32,
}

struct JournalEntry {
    job: JobReceipt,
    published_ns: u64,
    seen_ns: u64,
    finished_ns: u64,
    timeout_ns: u64,
}

impl JournalEntry {
    fn matches(&self, job: JobReceipt) -> bool {
        self.job.generation == job.generation && self.job.phase == job.phase
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "phase":self.job.phase, "job":self.job.generation, "layer":self.job.layer,
            "rows":self.job.rows, "misses":self.job.misses, "workers":self.job.workers,
            "gpu_published_ns":self.published_ns, "cpu_seen_ns":self.seen_ns,
            "cpu_finished_ns":self.finished_ns, "gpu_timeout_ns":self.timeout_ns,
        })
    }
}

pub(super) struct JobJournal {
    origin: Instant,
    entries: Mutex<VecDeque<JournalEntry>>,
}

impl Default for JobJournal {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            entries: Mutex::new(VecDeque::with_capacity(HISTORY)),
        }
    }
}

impl JobJournal {
    fn now(&self) -> u64 {
        self.origin.elapsed().as_nanos().max(1) as u64
    }

    // The GPU publishes the header before workers observe the job number.
    // Every worker can mark receipt. One timestamp wins before the first barrier.
    pub(super) unsafe fn observe(&self, clock: *mut JobClock) {
        let seen = unsafe { AtomicU64::from_ptr(ptr::addr_of_mut!((*clock).cpu_seen_ns)) };
        if seen.load(Ordering::Relaxed) == 0 {
            let _ = seen.compare_exchange(0, self.now(), Ordering::Release, Ordering::Relaxed);
        }
    }

    pub(super) unsafe fn finish(&self, clock: *mut JobClock, job: JobReceipt) {
        let seen = unsafe { AtomicU64::from_ptr(ptr::addr_of_mut!((*clock).cpu_seen_ns)) };
        let entry = JournalEntry {
            job,
            published_ns: unsafe { ptr::read_volatile(ptr::addr_of!((*clock).published_ns)) },
            seen_ns: seen.load(Ordering::Acquire),
            finished_ns: self.now(),
            timeout_ns: 0,
        };
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(late) = entries.back_mut().filter(|last| last.matches(job)) {
            late.seen_ns = entry.seen_ns;
            late.finished_ns = entry.finished_ns;
        } else {
            push(&mut entries, entry);
        }
    }

    // Only called after the executor has fenced the GPU. Give a worker that
    // observed the job a bounded opportunity to publish its late receipt.
    pub(super) unsafe fn log_timeout(
        &self,
        clock: *mut JobClock,
        job: JobReceipt,
        completed: impl Fn() -> u32,
    ) -> Option<&'static str> {
        let seen_at_timeout =
            unsafe { ptr::read_volatile(ptr::addr_of!((*clock).cpu_seen_at_timeout_ns)) };
        let gpu_timeout_ns = unsafe { ptr::read_volatile(ptr::addr_of!((*clock).timeout_ns)) };
        let gpu_published_ns = unsafe { ptr::read_volatile(ptr::addr_of!((*clock).published_ns)) };
        if gpu_timeout_ns == 0 {
            eprintln!("CPU timeout without a GPU timestamp");
            return None;
        }
        let limit = Instant::now() + Duration::from_secs(1);
        while seen_at_timeout != 0 && completed() != job.generation && Instant::now() < limit {
            thread::sleep(Duration::from_millis(1));
        }
        let finished = completed() == job.generation;
        let class = timeout_class(seen_at_timeout != 0, finished);
        let (recent, cpu_finished_ns) = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let finished_ns =
                if let Some(entry) = entries.back_mut().filter(|entry| entry.matches(job)) {
                    entry.timeout_ns = gpu_timeout_ns;
                    Some(entry.finished_ns)
                } else {
                    push(
                        &mut entries,
                        JournalEntry {
                            job,
                            published_ns: gpu_published_ns,
                            seen_ns: seen_at_timeout,
                            finished_ns: 0,
                            timeout_ns: gpu_timeout_ns,
                        },
                    );
                    None
                };
            (
                entries.iter().map(JournalEntry::json).collect::<Vec<_>>(),
                finished_ns,
            )
        };
        eprintln!(
            "CPU timeout {}",
            serde_json::json!({
                "class": class,
                "phase":job.phase, "job":job.generation, "layer":job.layer,
                "rows":job.rows, "misses":job.misses, "workers":job.workers,
                "gpu_published_ns":gpu_published_ns, "gpu_timeout_ns":gpu_timeout_ns,
                "cpu_seen_ns":seen_at_timeout, "cpu_finished_ns":cpu_finished_ns,
                "recent":recent,
            }),
        );
        Some(class)
    }
}

fn push(entries: &mut VecDeque<JournalEntry>, entry: JournalEntry) {
    if entries.len() == HISTORY {
        entries.pop_front();
    }
    entries.push_back(entry);
}

fn timeout_class(seen: bool, finished: bool) -> &'static str {
    match (seen, finished) {
        (false, _) => "not_seen",
        (true, true) => "finished_late",
        (true, false) => "seen_without_completion",
    }
}

#[cfg(test)]
#[test]
fn attributes_timeout_at_the_gpu_deadline() {
    assert_eq!(timeout_class(false, false), "not_seen");
    assert_eq!(timeout_class(false, true), "not_seen");
    assert_eq!(timeout_class(true, true), "finished_late");
    assert_eq!(timeout_class(true, false), "seen_without_completion");
}

#[cfg(test)]
#[test]
fn late_receipt_completes_the_existing_timeout_entry() {
    let journal = JobJournal::default();
    let mut clock = JobClock {
        published_ns: 1,
        timeout_ns: 2,
        cpu_seen_ns: 0,
        cpu_seen_at_timeout_ns: 0,
    };
    let job = JobReceipt {
        phase: "token",
        generation: 7,
        layer: 5,
        rows: 1,
        misses: 4,
        workers: 8,
    };
    unsafe {
        journal.log_timeout(&mut clock, job, || 6);
        journal.observe(&mut clock);
        journal.finish(&mut clock, job);
    }
    let entries = journal.entries.lock().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].timeout_ns, 2);
    assert!(entries[0].finished_ns >= entries[0].seen_ns && entries[0].seen_ns > 0);
}
