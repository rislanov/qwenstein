use crate::{
    embedding::WIDTH,
    gguf::{GgmlType, Model},
    quant::{Activation, RowKernel, swiglu_in_place},
};
use std::{
    cell::UnsafeCell,
    ffi::c_void,
    io,
    num::NonZeroUsize,
    ptr::{self, NonNull},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use super::{
    arena::ExpertArena,
    cpu_rows::{self, RowMode, Rows4},
    ffi,
    plan::{BLOCKS, EXPERTS, Plan, expert_planes},
};

#[path = "cpu_plan.rs"]
mod cpu_plan;
pub use cpu_plan::worker_limit;
use cpu_plan::{CpuPlan, Topology};
#[path = "cpu_prefill.rs"]
mod prefill;
pub(super) use prefill::{PrefillTimeout, PrefillWork};
#[path = "cpu_job_log.rs"]
mod job_log;
use job_log::{JobClock, JobJournal, JobReceipt};

const IDLE: u32 = 0;
const DECODE: u32 = 1;
const PREFILL: u32 = 2;
const COLS: usize = 8;
const ROUTED: usize = 8;
const MISSES: usize = 64;
const HIDDEN: usize = 512;
const Q8K_BYTES: usize = 292;
const INPUT_BYTES: usize = 8 * Q8K_BYTES;

#[repr(C, align(64))]
pub(super) struct QvJob {
    job: u32,
    layer: u32,
    n_miss: u32,
    n_cols: u32,
    ranked_misses: u32,
    padding0: u32,
    clock: JobClock,
    padding_clock: [u32; 2],
    expert: [u16; MISSES],
    weight: [[f32; COLS]; MISSES],
    x_q8k: [[u8; INPUT_BYTES]; COLS],
    done: u32,
    status: u32,
    padding1: [u32; 14],
    y: [[f32; WIDTH]; COLS],
    miss_by_rank: [[u8; ROUTED]; COLS],
}

const _: () = {
    assert!(size_of::<QvJob>() == 86592);
    assert!(align_of::<QvJob>() == 64);
    assert!(std::mem::offset_of!(QvJob, clock) == 24);
    assert!(std::mem::offset_of!(QvJob, x_q8k) == 2240);
    assert!(std::mem::offset_of!(QvJob, done) == 20928);
    assert!(std::mem::offset_of!(QvJob, y) == 20992);
    assert!(std::mem::offset_of!(QvJob, miss_by_rank) == 86528);
};

pub(super) struct MappedJob(NonNull<QvJob>, JobJournal);

// GPU release and CPU acquire publish the input, including the timing header.
// Workers claim its observation timestamp until the done doorbell gives it back.
unsafe impl Send for MappedJob {}
unsafe impl Sync for MappedJob {}

impl MappedJob {
    pub(super) fn allocate() -> io::Result<Arc<Self>> {
        let mut job = ptr::null_mut();
        let mut bytes = 0;
        check(
            unsafe { ffi::qw_alloc_doorbells(&mut job, &mut bytes) },
            "allocate mapped job",
        )?;
        let job = NonNull::new(job.cast::<QvJob>())
            .ok_or_else(|| io::Error::other("CUDA returned a null job"))?;
        let owner = Self(job, JobJournal::default());
        if bytes != size_of::<QvJob>() || job.as_ptr().addr() % align_of::<QvJob>() != 0 {
            return Err(io::Error::other("mapped job ABI mismatch"));
        }
        Ok(Arc::new(owner))
    }

    pub(super) fn pointer(&self) -> *mut c_void {
        self.0.as_ptr().cast()
    }

    fn generation(&self) -> u32 {
        unsafe { ptr::read_volatile(ptr::addr_of!((*self.0.as_ptr()).job)) }
    }

    fn completed(&self) -> u32 {
        unsafe {
            AtomicU32::from_ptr(ptr::addr_of_mut!((*self.0.as_ptr()).done)).load(Ordering::Acquire)
        }
    }

    fn clock(&self) -> *mut JobClock {
        unsafe { ptr::addr_of_mut!((*self.0.as_ptr()).clock) }
    }

    fn receipt(&self, generation: u32, workers: u32) -> JobReceipt {
        let job = self.0.as_ptr();
        let rows = unsafe { ptr::read_volatile(ptr::addr_of!((*job).n_cols)) };
        JobReceipt {
            phase: if rows == 1 { "token" } else { "window" },
            generation,
            layer: unsafe { ptr::read_volatile(ptr::addr_of!((*job).layer)) },
            rows,
            misses: unsafe { ptr::read_volatile(ptr::addr_of!((*job).n_miss)) },
            workers,
        }
    }

    fn publish(&self, generation: u32, error: u32) {
        let job = self.0.as_ptr();
        unsafe { ptr::write_volatile(ptr::addr_of_mut!((*job).status), error) };
        fence(Ordering::Release);
        unsafe {
            std::arch::x86_64::_mm_sfence();
            AtomicU32::from_ptr(ptr::addr_of_mut!((*job).done))
                .store(generation, Ordering::Release);
        }
    }
}

impl Drop for MappedJob {
    fn drop(&mut self) {
        unsafe { ffi::qw_free_doorbells(self.pointer()) }
    }
}

#[cfg_attr(windows, link(name = "synchronization"))]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        expected: *const c_void,
        bytes: usize,
        timeout: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

#[cfg_attr(windows, link(name = "kernel32"))]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut c_void;
    fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
}

#[repr(align(64))]
#[derive(Default)]
struct CacheAligned(AtomicU32);

struct Metrics {
    enabled: AtomicBool,
    epoch: Instant,
    started: AtomicU64,
    nanos: AtomicU64,
    misses: [AtomicU32; BLOCKS],
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            epoch: Instant::now(),
            started: AtomicU64::new(0),
            nanos: AtomicU64::new(0),
            misses: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }
}

impl Metrics {
    fn now(&self) -> u64 {
        self.epoch.elapsed().as_nanos() as u64
    }

    fn begin(&self) {
        if self.enabled.load(Ordering::Acquire) {
            self.started.store(self.now(), Ordering::Relaxed);
        }
    }

    fn complete(&self, job_data: &JobData<'_>) {
        if self.enabled.load(Ordering::Acquire) {
            let duration = self
                .now()
                .saturating_sub(self.started.load(Ordering::Relaxed));
            self.nanos.fetch_add(duration, Ordering::Relaxed);
            self.misses[job_data.layer].store(job_data.experts.len() as u32, Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
struct Control {
    active: CacheAligned,
    stop: AtomicU32,
    test_mode: AtomicU32,
    cancel_prefill: AtomicBool,
    metrics: Metrics,
    row_mode: AtomicU32,
    prefill: OnceLock<Arc<PrefillWork>>,
}

impl Control {
    fn wake(&self, active: bool) {
        self.wake_mode(if active { DECODE } else { IDLE });
    }

    fn wake_mode(&self, mode: u32) {
        let before = self.active.0.swap(mode, Ordering::AcqRel);
        if mode != IDLE && before == IDLE {
            unsafe { WakeByAddressAll(self.active.0.as_ptr().cast()) };
        }
    }

    fn wait(&self) {
        let inactive = 0u32;
        unsafe {
            WaitOnAddress(
                self.active.0.as_ptr().cast(),
                (&inactive as *const u32).cast(),
                size_of::<u32>(),
                u32::MAX,
            );
        }
    }
}

#[derive(Default)]
struct SpinBarrier {
    count: CacheAligned,
    sense: CacheAligned,
}

impl SpinBarrier {
    fn wait(&self, sense: &mut u32, workers: u32) {
        *sense ^= 1;
        if self.count.0.fetch_add(1, Ordering::AcqRel) == workers - 1 {
            self.count.0.store(0, Ordering::Relaxed);
            self.sense.0.store(*sense, Ordering::Release);
        } else {
            while self.sense.0.load(Ordering::Acquire) != *sense {
                std::hint::spin_loop();
            }
        }
    }
}

/// One writer per index in every phase. A completion barrier precedes reads in
/// the next phase, and no subsequent job may reuse the storage before done.
struct PhaseBuffer<T>(Box<[UnsafeCell<T>]>);
unsafe impl<T: Send> Sync for PhaseBuffer<T> {}

impl<T: Default + Copy> PhaseBuffer<T> {
    fn new(size: usize) -> Self {
        Self((0..size).map(|_| UnsafeCell::new(T::default())).collect())
    }

    unsafe fn store(&self, i: usize, item: T) {
        unsafe { *self.0[i].get() = item };
    }

    unsafe fn load(&self, i: usize) -> T {
        unsafe { *self.0[i].get() }
    }
}

struct Buffers {
    gate_up: PhaseBuffer<f32>,
    activation: PhaseBuffer<u32>,
    phase: SpinBarrier,
    arrivals: CacheAligned,
    status: AtomicU32,
    workers: u32,
}

impl Buffers {
    fn new(workers: usize) -> Self {
        Self {
            gate_up: PhaseBuffer::new(MISSES * COLS * 2 * HIDDEN),
            activation: PhaseBuffer::new(MISSES * COLS * (2 * Q8K_BYTES / 4)),
            phase: SpinBarrier::default(),
            arrivals: CacheAligned::default(),
            status: AtomicU32::new(0),
            workers: workers as u32,
        }
    }

    fn complete(
        &self,
        mapped: &MappedJob,
        generation: u32,
        job_data: Option<&JobData<'_>>,
        metrics: &Metrics,
    ) {
        self.finish(|status| {
            if let Some(job_data) = job_data {
                metrics.complete(job_data);
            }
            unsafe {
                mapped
                    .1
                    .finish(mapped.clock(), mapped.receipt(generation, self.workers));
            }
            mapped.publish(generation, status);
        });
    }

    fn finish(&self, publish: impl FnOnce(u32)) {
        if self.arrivals.0.fetch_add(1, Ordering::AcqRel) == self.workers - 1 {
            self.arrivals.0.store(0, Ordering::Relaxed);
            publish(self.status.swap(0, Ordering::AcqRel));
        }
    }
}

struct ExpertLayer<'a> {
    experts: Box<[[&'a [u8]; 3]]>,
    gate: RowKernel,
    down: RowKernel,
    kinds: [GgmlType; 3],
}

impl<'a> ExpertLayer<'a> {
    fn new(layer: usize, planes: impl Fn(usize) -> [&'a [u8]; 3]) -> io::Result<Self> {
        let (gate, down) = match layer {
            0..8 => (GgmlType::Iq4Xs, GgmlType::Q5K),
            8..32 => (GgmlType::Q4K, GgmlType::Q5K),
            _ => (GgmlType::Q5K, GgmlType::Q6K),
        };
        Ok(Self {
            experts: (0..EXPERTS).map(planes).collect(),
            gate: RowKernel::new(gate, WIDTH)?,
            down: RowKernel::new(down, HIDDEN)?,
            kinds: [gate, gate, down],
        })
    }

    fn row(&self, plane: usize, expert: usize, row: usize) -> (&RowKernel, &[u8]) {
        let kernel = if plane == 2 { &self.down } else { &self.gate };
        let width = kernel.row_bytes();
        let offset = row * width;
        (kernel, &self.experts[expert][plane][offset..offset + width])
    }
}

fn check(code: i32, stage: &str) -> io::Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(io::Error::other(format!("{stage}: backend status {code}")))
    }
}

#[derive(Clone, Copy)]
struct WorkShare {
    begin: usize,
    end: usize,
    denominator: usize,
}

impl WorkShare {
    fn rows(self, total: usize) -> std::ops::Range<usize> {
        total * self.begin / self.denominator..total * self.end / self.denominator
    }
}

// A CLI process owns one placement, including calibration, diagnostics and
// pool rebuilds during rollback. Never probe again from a pinned host thread.
static CPU_PLAN: OnceLock<CpuPlan> = OnceLock::new();

pub(super) fn detect_plan(limit: Option<NonZeroUsize>) -> io::Result<CpuPlan> {
    let mut cpu = Topology::default();
    check(
        // The backend writes at most one entry per bit in the group mask.
        unsafe {
            ffi::qw_cpu_topology(
                &mut cpu.group,
                &mut cpu.allowed,
                cpu.core.as_mut_ptr(),
                cpu.class.as_mut_ptr(),
            )
        },
        "query CPU topology",
    )?;
    cpu.plan(limit)
}

impl std::fmt::Display for CpuPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CPU placement: group={} workers={} logical={:?} host={}",
            self.group,
            self.workers.len(),
            self.workers,
            self.host
        )
    }
}

/// Select the process-wide worker cap before mapping the model weights.
pub fn configure_cpu_workers(limit: Option<NonZeroUsize>) -> io::Result<()> {
    let plan = CpuPlan::configure(&CPU_PLAN, limit, detect_plan)?;
    eprintln!("{plan}");
    Ok(())
}

fn cpu_plan() -> io::Result<&'static CpuPlan> {
    // Library callers and standalone tests default to automatic placement.
    match CPU_PLAN.get() {
        Some(plan) => Ok(plan),
        None => CpuPlan::configure(&CPU_PLAN, None, detect_plan),
    }
}

fn pin_worker(index: usize, plan: &CpuPlan) -> io::Result<()> {
    check(
        unsafe { ffi::qw_pin_cpu(plan.group, plan.workers[index], ptr::null_mut()) },
        "pin CPU worker",
    )?;
    if unsafe { SetThreadPriority(GetCurrentThread(), 2) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

fn shares(
    layers: Option<&[ExpertLayer<'_>]>,
    plan: &CpuPlan,
    tune: bool,
) -> io::Result<Vec<WorkShare>> {
    let workers = plan.workers.len();
    let rates = if let Some(layers) = layers.filter(|_| tune) {
        let start = Instant::now();
        let input = (0..WIDTH)
            .map(|i| (i % 65) as f32 / 64.0 - 0.5)
            .collect::<Vec<_>>();
        let (row, _) = layers[20].row(0, 0, 0);
        let mut bytes = vec![0; row.activation_words()];
        let activation = row.encode(&input, &mut bytes)?;
        let rates = thread::scope(|scope| {
            let mut probes = Vec::with_capacity(workers);
            for index in 0..workers {
                let activation = &activation;
                probes.push(thread::Builder::new().spawn_scoped(scope, move || {
                    pin_worker(index, plan)?;
                    let begin = Instant::now();
                    for _ in 0..16 {
                        for lane in 0..HIDDEN {
                            let (kernel, row) = layers[20].row(0, 0, lane);
                            std::hint::black_box(kernel.dot(row, activation)?);
                        }
                    }
                    let nanos = begin.elapsed().as_nanos().max(1) as usize;
                    Ok::<_, io::Error>((1_000_000_000_000 / nanos).max(1))
                })?);
            }
            probes
                .into_iter()
                .map(|probe| {
                    probe
                        .join()
                        .map_err(|_| io::Error::other("CPU calibration worker panicked"))?
                })
                .collect::<io::Result<Vec<_>>>()
        })?;
        eprintln!(
            "CPU calibration: workers={workers} elapsed_s={:.6} row_rates={rates:?}",
            start.elapsed().as_secs_f64()
        );
        rates
    } else {
        vec![1; workers]
    };
    let denominator = rates.iter().sum();
    let mut begin = 0;
    Ok(rates
        .into_iter()
        .map(|rate| {
            let share = WorkShare {
                begin,
                end: begin + rate,
                denominator,
            };
            begin += rate;
            share
        })
        .collect())
}

struct JobData<'a> {
    layer: usize,
    scores: &'a [[f32; COLS]],
    experts: &'a [u16],
    input: &'a [[u8; INPUT_BYTES]],
    destination: *mut [f32; WIDTH],
    miss_by_rank: Option<&'a [[u8; ROUTED]]>,
    per_miss_output: bool,
}

impl<'a> JobData<'a> {
    // Called only after acquiring a new generation. GPU stops writing the
    // job data until it sees done, and each CPU worker owns distinct y rows.
    unsafe fn read(mapped: &'a MappedJob) -> io::Result<Self> {
        let data = mapped.0.as_ptr();
        let (layer, count, cols) = unsafe {
            (
                ptr::addr_of!((*data).layer).read() as usize,
                ptr::addr_of!((*data).n_miss).read() as usize,
                ptr::addr_of!((*data).n_cols).read() as usize,
            )
        };
        if layer >= 40 || !(1..=MISSES).contains(&count) || !(1..=COLS).contains(&cols) {
            return Err(io::Error::other("invalid mapped job extent"));
        }
        let job_data = unsafe {
            let rank_mode = ptr::addr_of!((*data).ranked_misses).read();
            let per_miss_output = rank_mode == 3;
            if per_miss_output && (cols != 1 || count > ROUTED) {
                return Err(io::Error::other("invalid scalar per-miss output extent"));
            }
            let ranked = cols > 1 && rank_mode != 0;
            Self {
                layer,
                scores: std::slice::from_raw_parts(ptr::addr_of!((*data).weight).cast(), count),
                experts: std::slice::from_raw_parts(ptr::addr_of!((*data).expert).cast(), count),
                input: std::slice::from_raw_parts(ptr::addr_of!((*data).x_q8k).cast(), cols),
                destination: ptr::addr_of_mut!((*data).y).cast(),
                per_miss_output,
                miss_by_rank: ranked.then(|| {
                    std::slice::from_raw_parts(ptr::addr_of!((*data).miss_by_rank).cast(), cols)
                }),
            }
        };
        if job_data.experts.iter().any(|&id| id >= 256) {
            return Err(io::Error::other("invalid mapped expert ID"));
        }
        if let Some(order) = job_data.miss_by_rank
            && order
                .iter()
                .flatten()
                .any(|&miss| miss != u8::MAX && usize::from(miss) >= count)
        {
            return Err(io::Error::other("invalid mapped miss rank"));
        }
        Ok(job_data)
    }

    fn write(&self, col: usize, row: usize, value: f32) {
        unsafe { ptr::write_volatile(self.destination.add(col).cast::<f32>().add(row), value) };
    }
}

fn gate_up<const WINDOW: bool>(
    work: WorkShare,
    job_data: &JobData<'_>,
    weights: &ExpertLayer<'_>,
    scratch: &Buffers,
    batch: Option<Rows4>,
    pairs: &[usize],
) -> io::Result<()> {
    let mut input: [Option<Activation<'_>>; COLS] = std::array::from_fn(|_| None);
    for (dst, bytes) in input.iter_mut().zip(job_data.input) {
        *dst = Some(Activation::from_routed_q8k(WIDTH, bytes)?);
    }
    let groups = if WINDOW {
        pairs.len()
    } else {
        job_data.experts.len()
    };
    let mut rows = work.rows(groups * 2 * HIDDEN);
    while let Some(i) = rows.next() {
        let group = i / (2 * HIDDEN);
        let (miss, col) = if WINDOW {
            (pairs[group] / COLS, pairs[group] % COLS)
        } else {
            (group, 0)
        };
        let plane = (i / HIDDEN) % 2;
        let lane = i % HIDDEN;
        let expert = job_data.experts[miss] as usize;
        let dst = ((miss * COLS + col) * 2 + plane) * HIDDEN + lane;
        if let Some(batch) = batch
            && rows.len() >= 3
            && lane + 4 <= HIDDEN
        {
            let weights_rows =
                std::array::from_fn(|offset| weights.row(plane, expert, lane + offset).1);
            let result = unsafe { batch(weights.kinds[plane], weights_rows, &job_data.input[col]) };
            for (offset, value) in result.into_iter().enumerate() {
                unsafe { scratch.gate_up.store(dst + offset, value) };
            }
            rows.start += 3;
            continue;
        }
        let (kernel, row) = weights.row(plane, expert, lane);
        let result = kernel.dot(row, input[col].as_ref().unwrap())?;
        unsafe { scratch.gate_up.store(dst, result) };
    }
    Ok(())
}

fn activate<const WINDOW: bool>(
    work: WorkShare,
    job_data: &JobData<'_>,
    scratch: &Buffers,
    kernel: &RowKernel,
    pairs: &[usize],
) -> io::Result<()> {
    let groups = if WINDOW {
        pairs.len()
    } else {
        job_data.experts.len()
    };
    let mut gate = [0.0f32; 256];
    let mut up = [0.0f32; 256];
    let mut words = [0u32; Q8K_BYTES / 4];
    for index in work.rows(groups * 2) {
        let pair = if WINDOW {
            pairs[index / 2]
        } else {
            index / 2 * COLS
        };
        let block = index % 2;
        let base = pair * 2 * HIDDEN + block * 256;
        for i in 0..256 {
            gate[i] = unsafe { scratch.gate_up.load(base + i) };
            up[i] = unsafe { scratch.gate_up.load(base + HIDDEN + i) };
        }
        swiglu_in_place(&mut gate, &up)?;
        kernel.encode(&gate, &mut words)?;
        let dst = (pair * 2 + block) * (Q8K_BYTES / 4);
        for (i, word) in words.into_iter().enumerate() {
            unsafe { scratch.activation.store(dst + i, word) };
        }
    }
    Ok(())
}

fn down_per_miss(
    work: WorkShare,
    job_data: &JobData<'_>,
    weights: &ExpertLayer<'_>,
    scratch: &Buffers,
) -> io::Result<()> {
    let reads = 2 * Q8K_BYTES;
    for (miss, &expert) in job_data.experts.iter().enumerate() {
        let index = miss * COLS * (reads / 4);
        // The completed activation phase owns both aligned blocks for this miss.
        let bytes = unsafe {
            std::slice::from_raw_parts(scratch.activation.0.as_ptr().add(index).cast(), reads)
        };
        let input = Activation::from_routed_q8k(HIDDEN, bytes)?;
        for row in work.rows(WIDTH) {
            let (kernel, weight) = weights.row(2, usize::from(expert), row);
            job_data.write(miss, row, kernel.dot(weight, &input)?);
        }
    }
    Ok(())
}

fn down<const RANKED: bool>(
    work: WorkShare,
    job_data: &JobData<'_>,
    weights: &ExpertLayer<'_>,
    scratch: &Buffers,
    batch: Option<Rows4>,
) -> io::Result<()> {
    let mut rows = work.rows(WIDTH);
    while let Some(row) = rows.next() {
        let count = if batch.is_some() && rows.len() >= 3 {
            4
        } else {
            1
        };
        for col in 0..job_data.input.len() {
            let mut values = [0.0; 4];
            let ranks = if RANKED {
                &job_data.miss_by_rank.unwrap()[col][..]
            } else {
                &[]
            };
            let terms = if RANKED {
                ranks.len()
            } else {
                job_data.experts.len()
            };
            for term in 0..terms {
                let miss = if RANKED {
                    let index = ranks[term];
                    if index == u8::MAX {
                        continue;
                    }
                    usize::from(index)
                } else {
                    term
                };
                let expert = job_data.experts[miss];
                let weight = job_data.scores[miss][col];
                if weight == 0.0 {
                    continue;
                }
                let reads = 2 * Q8K_BYTES;
                let index = (miss * COLS + col) * (reads / 4);
                // The activation phase finished. Its aligned cells form
                // both Q8_K blocks of a contiguous 512-wide input.
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        scratch.activation.0.as_ptr().add(index).cast(),
                        reads,
                    )
                };
                if let Some(batch) = batch.filter(|_| count == 4) {
                    let weights_rows =
                        std::array::from_fn(|i| weights.row(2, expert as usize, row + i).1);
                    let products = unsafe { batch(weights.kinds[2], weights_rows, bytes) };
                    for (output, product) in values.iter_mut().zip(products) {
                        *output += weight * product;
                    }
                } else {
                    let input = Activation::from_routed_q8k(HIDDEN, bytes)?;
                    let (kernel, w) = weights.row(2, expert as usize, row);
                    values[0] += weight * kernel.dot(w, &input)?;
                }
            }
            for (offset, &value) in values[..count].iter().enumerate() {
                job_data.write(col, row + offset, value);
            }
        }
        rows.start += count - 1;
    }
    Ok(())
}

fn synthetic(work: WorkShare, job_data: &JobData<'_>) {
    for (col, bytes) in job_data.input.iter().enumerate() {
        let sum: u32 = bytes.iter().map(|&b| u32::from(b)).sum();
        for row in work.rows(WIDTH) {
            job_data.write(col, row, (sum + row as u32) as f32);
        }
    }
}

fn phase(buffers: &Buffers, work: impl FnOnce() -> io::Result<()>) {
    if buffers.status.load(Ordering::Acquire) == 0 {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        if !matches!(result, Ok(Ok(()))) {
            buffers.status.store(1, Ordering::Release);
        }
    }
}

fn worker(
    index: usize,
    plan: &CpuPlan,
    work: WorkShare,
    mapped: &MappedJob,
    control: &Control,
    buffers: &Buffers,
    layers: Option<&[ExpertLayer<'_>]>,
    down_pack: &RowKernel,
    ready: &mpsc::Sender<io::Result<()>>,
) {
    let initialized = pin_worker(index, plan);
    let failed = initialized.is_err();
    if ready.send(initialized).is_err() || failed {
        return;
    }
    let mut last = mapped.completed();
    let mut last_prefill = 0;
    let mut sense = 0u32;
    loop {
        let generation = loop {
            if control.stop.load(Ordering::Acquire) != 0 {
                return;
            }
            let mode = control.active.0.load(Ordering::Acquire);
            if mode == IDLE {
                control.wait();
                continue;
            }
            if mode == PREFILL {
                let prefill = control
                    .prefill
                    .get()
                    .expect("published prefill worker mode");
                let observed = prefill.generation();
                if observed != 0 && observed != last_prefill && observed != prefill.completed() {
                    #[cfg(test)]
                    if control.test_mode.load(Ordering::Acquire) == 6
                        && !control.cancel_prefill.load(Ordering::Acquire)
                    {
                        std::hint::spin_loop();
                        continue;
                    }
                    last_prefill = observed;
                    prefill.run(
                        index, work, control, buffers, layers, down_pack, observed, &mut sense,
                        &mapped.1,
                    );
                }
                std::hint::spin_loop();
                continue;
            }
            let observed = mapped.generation();
            if observed != 0 && observed != last {
                break observed;
            }
            std::hint::spin_loop();
        };
        fence(Ordering::Acquire);
        last = generation;
        unsafe { mapped.1.observe(mapped.clock()) };
        if index == 0 {
            control.metrics.begin();
        }
        let job_data = unsafe { JobData::read(mapped) };
        let batch = cpu_rows::select(RowMode::from_bits(control.row_mode.load(Ordering::Acquire)));
        if job_data.is_err() {
            buffers.status.store(1, Ordering::Release);
        }
        let pair_indices;
        let pairs: &[usize] = if let (Ok(job_data), Some(_)) = (&job_data, layers)
            && job_data.input.len() > 1
        {
            let mut active = [0; MISSES * COLS];
            let mut length = 0;
            for (miss, scores) in job_data.scores.iter().enumerate() {
                for (col, &weight) in scores[..job_data.input.len()].iter().enumerate() {
                    if weight != 0.0 {
                        active[length] = miss * COLS + col;
                        length += 1;
                    }
                }
            }
            pair_indices = active;
            &pair_indices[..length]
        } else {
            &[]
        };
        phase(buffers, || {
            if index == 0 {
                match control.test_mode.swap(0, Ordering::AcqRel) {
                    1 => std::thread::sleep(Duration::from_millis(300)),
                    2 => panic!("simulated C6 CPU worker panic"),
                    4 => std::thread::sleep(Duration::from_millis(100)),
                    _ => {}
                }
            }
            if let (Ok(job_data), Some(layers)) = (&job_data, layers) {
                let weights = &layers[job_data.layer];
                if job_data.input.len() == 1 {
                    gate_up::<false>(work, job_data, weights, buffers, batch, pairs)?;
                } else {
                    gate_up::<true>(work, job_data, weights, buffers, batch, pairs)?;
                }
            }
            Ok(())
        });
        buffers.phase.wait(&mut sense, buffers.workers);
        phase(buffers, || {
            if let (Ok(job_data), Some(_)) = (&job_data, layers) {
                if job_data.input.len() == 1 {
                    activate::<false>(work, job_data, buffers, down_pack, pairs)?;
                } else {
                    activate::<true>(work, job_data, buffers, down_pack, pairs)?;
                }
            }
            Ok(())
        });
        buffers.phase.wait(&mut sense, buffers.workers);
        phase(buffers, || {
            if let Ok(job_data) = &job_data {
                if let Some(layers) = layers {
                    let weights = &layers[job_data.layer];
                    if job_data.per_miss_output {
                        down_per_miss(work, job_data, weights, buffers)?;
                    } else if job_data.miss_by_rank.is_some() {
                        down::<true>(work, job_data, weights, buffers, batch)?;
                    } else {
                        down::<false>(work, job_data, weights, buffers, batch)?;
                    }
                } else {
                    synthetic(work, job_data);
                }
            }
            Ok(())
        });
        buffers.complete(mapped, generation, job_data.as_ref().ok(), &control.metrics);
    }
}

pub(super) struct CpuPool {
    mapped: Arc<MappedJob>,
    control: Arc<Control>,
    supervisor: Option<JoinHandle<()>>,
    plan: &'static CpuPlan,
    pin_host: bool,
}

pub(super) struct HostAffinity(usize);

impl Drop for HostAffinity {
    fn drop(&mut self) {
        unsafe { ffi::qw_restore_host(self.0) };
    }
}

#[derive(Clone)]
pub(super) enum ExpertSource {
    Mapping(Arc<Model>),
    Arena(Arc<ExpertArena>),
    Synthetic,
}

impl CpuPool {
    pub(super) fn row_mode(&self, mode: RowMode) -> io::Result<()> {
        if !mode.supported() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "configured CPU row mode is unavailable",
            ));
        }
        self.control.row_mode.store(mode as u32, Ordering::Release);
        Ok(())
    }

    pub(super) fn measure_token(&self) {
        let token = &self.control.metrics;
        token.nanos.store(0, Ordering::Relaxed);
        for misses in &token.misses {
            misses.store(0, Ordering::Relaxed);
        }
        token.enabled.store(true, Ordering::Release);
    }

    pub(super) fn stop_measurement(&self) {
        self.control.metrics.enabled.store(false, Ordering::Release);
    }

    pub(super) fn token_stats(&self) -> ([u32; BLOCKS], u64) {
        let token = &self.control.metrics;
        (
            std::array::from_fn(|layer| token.misses[layer].load(Ordering::Relaxed)),
            token.nanos.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(super) fn start(mapped: Arc<MappedJob>, model: Option<Arc<Model>>) -> io::Result<Self> {
        Self::start_with_source(
            mapped,
            model.map_or(ExpertSource::Synthetic, ExpertSource::Mapping),
        )
    }

    pub(super) fn start_with_source(
        mapped: Arc<MappedJob>,
        source: ExpertSource,
    ) -> io::Result<Self> {
        let defaults: serde_json::Value =
            serde_json::from_str(include_str!("../../profiles/cpu-host.json"))
                .expect("valid bundled CPU configuration");
        let configured = matches!(&source, ExpertSource::Arena(_));
        let plan = cpu_plan()?;
        let workers = plan.workers.len();
        let pin_host = defaults["pin_host"].as_bool().unwrap();
        let control = Arc::new(Control::default());
        let (ready, receipts) = mpsc::channel();
        let child_job = Arc::clone(&mapped);
        let child_control = Arc::clone(&control);
        let thread = thread::Builder::new()
            .name("qw-cpu-owner".into())
            .spawn(move || {
                // The source owns the immutable weight bytes until all scoped workers exit.
                let setup = || -> io::Result<_> {
                    let maps = match &source {
                        ExpertSource::Mapping(model) => Some(unsafe { model.map_weights()? }),
                        _ => None,
                    };
                    Ok((maps, RowKernel::new(GgmlType::Q5K, 256)?))
                };
                let (maps, down_pack) = match setup() {
                    Ok(value) => value,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let layers = || -> io::Result<_> {
                    if let ExpertSource::Arena(arena) = &source {
                        return (0..BLOCKS)
                            .map(|layer| {
                                ExpertLayer::new(layer, |expert| arena.planes(layer, expert))
                            })
                            .collect::<io::Result<Vec<_>>>()
                            .map(Some);
                    }
                    let Some(maps) = &maps else { return Ok(None) };
                    let plan = Plan::read(maps)?;
                    plan.experts
                        .into_iter()
                        .enumerate()
                        .map(|(i, planes)| {
                            ExpertLayer::new(i, |expert| expert_planes(planes, expert))
                        })
                        .collect::<io::Result<Vec<_>>>()
                        .map(Some)
                };
                let layers = match layers() {
                    Ok(value) => value,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let work = match shares(layers.as_deref(), plan, configured) {
                    Ok(work) => work,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let buffers = Buffers::new(workers);
                thread::scope(|scope| {
                    for (index, work) in work.into_iter().enumerate() {
                        let (mapped, control, buffers, pack, ready) =
                            (&*child_job, &*child_control, &buffers, &down_pack, &ready);
                        let layers = layers.as_deref();
                        let result = thread::Builder::new()
                            .name(format!("qw-cpu{index}"))
                            .spawn_scoped(scope, move || {
                                worker(
                                    index, plan, work, mapped, control, buffers, layers, pack,
                                    ready,
                                )
                            });
                        if let Err(error) = result {
                            let _ = ready.send(Err(error));
                            control.stop.store(1, Ordering::Release);
                            control.wake(true);
                            break;
                        }
                    }
                });
            })?;
        let mut pool = Self {
            mapped,
            control,
            supervisor: Some(thread),
            plan,
            pin_host,
        };
        for _ in 0..workers {
            match receipts.recv() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    pool.shutdown();
                    return Err(err);
                }
                Err(_) => {
                    pool.shutdown();
                    return Err(io::Error::other("CPU pool startup aborted"));
                }
            }
        }
        Ok(pool)
    }

    pub(super) fn host_affinity(&self) -> io::Result<Option<HostAffinity>> {
        if !self.pin_host {
            return Ok(None);
        }
        let mut previous = 0;
        check(
            unsafe { ffi::qw_pin_cpu(self.plan.group, self.plan.host, &mut previous) },
            "pin graph host outside the worker set",
        )?;
        Ok(Some(HostAffinity(previous)))
    }

    pub(super) fn activate(&self) {
        self.control.wake(true);
    }

    pub(super) fn activate_prefill(&self, work: &Arc<PrefillWork>) {
        self.control.prefill.get_or_init(|| Arc::clone(work));
        self.control.wake_mode(PREFILL);
    }

    pub(super) fn finish_prefill(&self, continuous: bool) {
        self.drain();
        self.control.wake(continuous);
    }

    pub(super) fn log_timeout(&self) {
        let workers = self.plan.workers.len() as u32;
        let job = &self.mapped;
        let receipt = job.receipt(job.generation(), workers);
        let _ = unsafe { job.1.log_timeout(job.clock(), receipt, || job.completed()) };
    }

    pub(super) fn log_prefill_timeout(&self, work: &PrefillWork) -> PrefillTimeout {
        work.log_timeout(&self.mapped.1, self.plan.workers.len() as u32)
    }

    pub(super) fn cancel_prefill(&self) {
        // After GPU rollback, let all workers reach the shared completion
        // barrier before stopping the pool or reusing its mapped buffer.
        self.control.cancel_prefill.store(true, Ordering::Release);
        self.finish_prefill(false);
        self.control.cancel_prefill.store(false, Ordering::Release);
    }

    pub(super) fn drain(&self) {
        while self.mapped.generation() != self.mapped.completed() {
            std::thread::yield_now();
        }
        if let Some(prefill) = self.control.prefill.get() {
            while prefill.generation() != prefill.completed() {
                std::thread::yield_now();
            }
        }
    }

    pub(super) fn idle(&self) {
        self.drain();
        self.control.wake(false);
    }

    #[cfg(test)]
    pub(super) fn set_cpu_test_mode(&self, test_mode: u32) {
        self.control.test_mode.store(test_mode, Ordering::Release);
    }

    fn shutdown(&mut self) {
        if let Some(thread) = self.supervisor.take() {
            self.control.stop.store(1, Ordering::Release);
            // Changing active prevents a waiter from missing the stop wakeup.
            self.control.wake(true);
            let _ = thread.join();
        }
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        // The caller has fenced GPU producers before it releases this owner.
        self.drain();
        self.shutdown();
    }
}
