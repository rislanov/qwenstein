use super::*;

const ROWS: usize = 2048;
const MAX_ROWS_PER_EXPERT: u32 = 16;
const ACT_WORDS: usize = 2 * Q8K_BYTES / size_of::<u32>();

#[repr(C, align(64))]
struct QvPrefillJob {
    job: u32,
    layer: u32,
    n_exp: u32,
    n_rows: u32,
    clock: JobClock,
    padding_clock: [u32; 4],
    expert: [u16; EXPERTS],
    first: [u32; EXPERTS + 1],
    sorted: [u32; ROWS],
    x_q8k: [[u8; INPUT_BYTES]; ROWS],
    padding_to_done: [u8; 60],
    done: u32,
    status: u32,
    padding1: [u32; 14],
    y: [[f32; WIDTH]; ROWS],
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<QvPrefillJob>() == 21_571_264 && align_of::<QvPrefillJob>() == 64);
    assert!(offset_of!(QvPrefillJob, clock) == 16);
    assert!(offset_of!(QvPrefillJob, expert) == 64 && offset_of!(QvPrefillJob, first) == 576);
    assert!(offset_of!(QvPrefillJob, sorted) == 1604 && offset_of!(QvPrefillJob, x_q8k) == 9796);
    assert!(
        offset_of!(QvPrefillJob, done) == 4_793_984
            && offset_of!(QvPrefillJob, status) == 4_793_988
    );
    assert!(offset_of!(QvPrefillJob, y) == 4_794_048);
};

pub(in crate::runtime) struct PrefillWork {
    mapped: NonNull<QvPrefillJob>,
    gate_up: PhaseBuffer<f32>,
    activation: PhaseBuffer<u32>,
    timing: Option<(Instant, AtomicU64)>,
}

#[derive(Debug)]
pub(in crate::runtime) struct PrefillTimeout {
    pub(in crate::runtime) class: &'static str,
    pub(in crate::runtime) job: u32,
    pub(in crate::runtime) layer: u32,
}

impl std::fmt::Display for PrefillTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("execute prefill: backend status 4")
    }
}

impl std::error::Error for PrefillTimeout {}

// GPU publication gives workers access to the inputs and observation timestamp.
// Workers hold the header and distinct output rows through the completion barrier.
unsafe impl Send for PrefillWork {}
unsafe impl Sync for PrefillWork {}

impl PrefillWork {
    pub(in crate::runtime) fn allocate() -> io::Result<Arc<Self>> {
        let mut job = ptr::null_mut();
        let mut bytes = 0;
        check(
            unsafe { ffi::qw_alloc_prefill_job(&mut job, &mut bytes) },
            "allocate prefill job",
        )?;
        let mapped = NonNull::new(job.cast::<QvPrefillJob>())
            .ok_or_else(|| io::Error::other("CUDA returned a null prefill job"))?;
        if bytes != size_of::<QvPrefillJob>()
            || mapped.as_ptr().addr() % align_of::<QvPrefillJob>() != 0
        {
            unsafe { ffi::qw_free_doorbells(job) };
            return Err(io::Error::other("mapped prefill job ABI mismatch"));
        }
        Ok(Arc::new(Self {
            mapped,
            gate_up: PhaseBuffer::new(ROWS * 2 * HIDDEN),
            activation: PhaseBuffer::new(ROWS * ACT_WORDS),
            timing: std::env::var_os("QWENSTEIN_ENGINE_PREFILL_CPU_TIME")
                .filter(|value| value == "1")
                .map(|_| (Instant::now(), AtomicU64::new(0))),
        }))
    }

    pub(in crate::runtime) fn bind(&self, context: *mut c_void) -> io::Result<()> {
        check(
            unsafe {
                ffi::qw_set_prefill_job(
                    context,
                    self.mapped.as_ptr().cast(),
                    size_of::<QvPrefillJob>(),
                )
            },
            "bind prefill job",
        )
    }

    pub(super) fn generation(&self) -> u32 {
        unsafe { ptr::read_volatile(ptr::addr_of!((*self.mapped.as_ptr()).job)) }
    }

    pub(super) fn completed(&self) -> u32 {
        unsafe {
            AtomicU32::from_ptr(ptr::addr_of_mut!((*self.mapped.as_ptr()).done))
                .load(Ordering::Acquire)
        }
    }

    fn clock(&self) -> *mut JobClock {
        unsafe { ptr::addr_of_mut!((*self.mapped.as_ptr()).clock) }
    }

    fn receipt(&self, generation: u32, workers: u32) -> JobReceipt {
        let job = self.mapped.as_ptr();
        JobReceipt {
            phase: "prefill",
            generation,
            layer: unsafe { ptr::read_volatile(ptr::addr_of!((*job).layer)) },
            rows: unsafe { ptr::read_volatile(ptr::addr_of!((*job).n_rows)) },
            misses: unsafe { ptr::read_volatile(ptr::addr_of!((*job).n_exp)) },
            workers,
        }
    }

    pub(super) fn log_timeout(&self, journal: &JobJournal, workers: u32) -> PrefillTimeout {
        let receipt = self.receipt(self.generation(), workers);
        let class = unsafe { journal.log_timeout(self.clock(), receipt, || self.completed()) };
        PrefillTimeout {
            class: class.unwrap_or("unknown"),
            job: receipt.generation,
            layer: receipt.layer,
        }
    }

    pub(in crate::runtime) fn failed(&self, generation: u32) -> bool {
        if generation == 0 || self.completed() != generation || self.generation() != generation {
            return false;
        }
        (unsafe { ptr::read_volatile(ptr::addr_of!((*self.mapped.as_ptr()).status)) }) != 0
    }

    #[cfg(test)]
    pub(in crate::runtime) fn packed_row(&self, row: usize) -> [u8; INPUT_BYTES] {
        assert_eq!(self.generation(), self.completed());
        assert!(row < ROWS);
        unsafe { ptr::addr_of!((*self.mapped.as_ptr()).x_q8k[row]).read() }
    }

    fn publish(&self, generation: u32, status: u32) {
        let job = self.mapped.as_ptr();
        unsafe { ptr::write_volatile(ptr::addr_of_mut!((*job).status), status) };
        fence(Ordering::Release);
        unsafe {
            std::arch::x86_64::_mm_sfence();
            AtomicU32::from_ptr(ptr::addr_of_mut!((*job).done))
                .store(generation, Ordering::Release);
        }
    }

    pub(super) fn run(
        &self,
        index: usize,
        work: WorkShare,
        control: &Control,
        buffers: &Buffers,
        layers: Option<&[ExpertLayer<'_>]>,
        down_pack: &RowKernel,
        generation: u32,
        sense: &mut u32,
        journal: &JobJournal,
    ) {
        fence(Ordering::Acquire);
        unsafe { journal.observe(self.clock()) };
        let job_data = unsafe { PrefillJobData::read(self) };
        if index == 0
            && let Some((clock, started)) = &self.timing
        {
            started.store(clock.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if job_data.is_err() {
            buffers.status.store(1, Ordering::Release);
        }
        phase(buffers, || {
            if index == 0 {
                match control.test_mode.swap(0, Ordering::AcqRel) {
                    3 => {
                        // The fixture delay must exceed the row-scaled device deadline.
                        let rows = job_data.as_ref().map_or(0, |job| job.input.len());
                        std::thread::sleep(Duration::from_millis(300 + rows as u64));
                    }
                    #[cfg(test)]
                    5 => {
                        while !control.cancel_prefill.load(Ordering::Acquire) {
                            thread::yield_now();
                        }
                    }
                    #[cfg(test)]
                    8 => return Err(io::Error::other("simulated prefill CPU computation error")),
                    _ => (),
                }
            }
            if !control.cancel_prefill.load(Ordering::Acquire)
                && let (Ok(job_data), Some(layers)) = (&job_data, layers)
            {
                self.gate_up(work, job_data, &layers[job_data.layer])?;
            }
            Ok(())
        });
        buffers.phase.wait(sense, buffers.workers);
        phase(buffers, || {
            if !control.cancel_prefill.load(Ordering::Acquire)
                && let (Ok(job_data), Some(_)) = (&job_data, layers)
            {
                self.activate(work, job_data.input.len(), down_pack)?;
            }
            Ok(())
        });
        buffers.phase.wait(sense, buffers.workers);
        phase(buffers, || {
            if !control.cancel_prefill.load(Ordering::Acquire)
                && let Ok(job_data) = &job_data
            {
                if let Some(layers) = layers {
                    self.down(work, job_data, &layers[job_data.layer])?;
                } else {
                    job_data.synthetic(work);
                }
            }
            Ok(())
        });
        buffers.finish(|status| {
            let timing =
                self.timing
                    .as_ref()
                    .zip(job_data.as_ref().ok())
                    .map(|((clock, started), p)| {
                        let elapsed = (clock.elapsed().as_nanos() as u64)
                            .saturating_sub(started.load(Ordering::Relaxed));
                        (
                            p.layer,
                            p.experts.len(),
                            p.input.len(),
                            elapsed as f64 * 1e-6,
                        )
                    });
            unsafe { journal.finish(self.clock(), self.receipt(generation, buffers.workers)) };
            self.publish(generation, status);
            if let Some((layer, experts, rows, ms)) = timing {
                eprintln!(
                    "prefill CPU layer={layer} experts={experts} rows={rows} cpu_job_ms={ms:.3}"
                );
            }
        });
    }

    fn gate_up(
        &self,
        work: WorkShare,
        job_data: &PrefillJobData<'_>,
        weights: &ExpertLayer<'_>,
    ) -> io::Result<()> {
        let input = job_data
            .input
            .iter()
            .map(|bytes| Activation::from_routed_q8k(WIDTH, bytes))
            .collect::<io::Result<Vec<_>>>()?;
        for index in work.rows(job_data.experts.len() * 2 * HIDDEN) {
            let group = index / (2 * HIDDEN);
            let plane = index / HIDDEN % 2;
            let lane = index % HIDDEN;
            let (kernel, w) = weights.row(plane, job_data.experts[group] as usize, lane);
            for row in job_data.rows(group) {
                let value = kernel.dot(w, &input[row])?;
                unsafe { self.gate_up.store((row * 2 + plane) * HIDDEN + lane, value) };
            }
        }
        Ok(())
    }

    fn activate(&self, work: WorkShare, rows: usize, pack: &RowKernel) -> io::Result<()> {
        let mut gate = [0.0; 256];
        let mut up = [0.0; 256];
        let mut words = [0; ACT_WORDS / 2];
        for index in work.rows(rows * 2) {
            let base = index / 2 * 2 * HIDDEN + index % 2 * 256;
            for i in 0..256 {
                gate[i] = unsafe { self.gate_up.load(base + i) };
                up[i] = unsafe { self.gate_up.load(base + HIDDEN + i) };
            }
            swiglu_in_place(&mut gate, &up)?;
            pack.encode(&gate, &mut words)?;
            for (i, word) in words.into_iter().enumerate() {
                unsafe { self.activation.store(index * words.len() + i, word) };
            }
        }
        Ok(())
    }

    fn down(
        &self,
        work: WorkShare,
        job_data: &PrefillJobData<'_>,
        weights: &ExpertLayer<'_>,
    ) -> io::Result<()> {
        for index in work.rows(job_data.experts.len() * WIDTH) {
            let group = index / WIDTH;
            let lane = index % WIDTH;
            let (kernel, w) = weights.row(2, job_data.experts[group] as usize, lane);
            for row in job_data.rows(group) {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.activation.0.as_ptr().add(row * ACT_WORDS).cast(),
                        2 * Q8K_BYTES,
                    )
                };
                let act = Activation::from_routed_q8k(HIDDEN, bytes)?;
                job_data.write(row, lane, kernel.dot(w, &act)?);
            }
        }
        Ok(())
    }
}

impl Drop for PrefillWork {
    fn drop(&mut self) {
        unsafe { ffi::qw_free_doorbells(self.mapped.as_ptr().cast()) };
    }
}

fn valid_groups(experts: &[u16], first: &[u32], rows: u32) -> bool {
    experts.iter().all(|&expert| usize::from(expert) < EXPERTS)
        && experts.windows(2).all(|w| w[0] < w[1])
        && first[0] == 0
        && first[experts.len()] == rows
        && first
            .windows(2)
            .all(|w| w[0] < w[1] && w[1] - w[0] <= MAX_ROWS_PER_EXPERT)
}

struct PrefillJobData<'a> {
    layer: usize,
    experts: &'a [u16],
    first: &'a [u32],
    input: &'a [[u8; INPUT_BYTES]],
    destination: *mut [f32; WIDTH],
}

impl<'a> PrefillJobData<'a> {
    unsafe fn read(work: &'a PrefillWork) -> io::Result<Self> {
        let job = work.mapped.as_ptr();
        let (layer, experts, rows) = unsafe {
            (
                ptr::addr_of!((*job).layer).read() as usize,
                ptr::addr_of!((*job).n_exp).read() as usize,
                ptr::addr_of!((*job).n_rows).read() as usize,
            )
        };
        if layer >= BLOCKS || !(1..=EXPERTS).contains(&experts) || !(1..=ROWS).contains(&rows) {
            return Err(io::Error::other("invalid mapped prefill extent"));
        }
        let job_data = unsafe {
            Self {
                layer,
                experts: std::slice::from_raw_parts(ptr::addr_of!((*job).expert).cast(), experts),
                first: std::slice::from_raw_parts(ptr::addr_of!((*job).first).cast(), experts + 1),
                input: std::slice::from_raw_parts(ptr::addr_of!((*job).x_q8k).cast(), rows),
                destination: ptr::addr_of_mut!((*job).y).cast(),
            }
        };
        if !valid_groups(job_data.experts, job_data.first, rows as u32) {
            return Err(io::Error::other("invalid mapped prefill expert groups"));
        }
        Ok(job_data)
    }

    fn rows(&self, expert: usize) -> std::ops::Range<usize> {
        self.first[expert] as usize..self.first[expert + 1] as usize
    }

    fn write(&self, row: usize, lane: usize, value: f32) {
        unsafe {
            self.destination
                .add(row)
                .cast::<f32>()
                .add(lane)
                .write_volatile(value)
        };
    }

    fn synthetic(&self, work: WorkShare) {
        for (row, input) in self.input.iter().enumerate() {
            let sum: u32 = input.iter().map(|&byte| u32::from(byte)).sum();
            for lane in work.rows(WIDTH) {
                self.write(row, lane, (sum + lane as u32) as f32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_increasing_experts_and_bad_extents() {
        assert!(valid_groups(&[0, 255], &[0, 16, 17], 17));
        assert!(!valid_groups(&[0, 0], &[0, 16, 17], 17));
        assert!(!valid_groups(&[0, 256], &[0, 16, 17], 17));
        assert!(!valid_groups(&[0], &[0, 17], 17));
        assert!(!valid_groups(&[0, 1], &[0, 3, 2], 2));
    }

    #[test]
    #[ignore = "requires original GGUF shards, trace fixture2100 and exclusive CUDA access"]
    fn prefill_cpu_vs_decode() {
        use crate::runtime::trace::{Kind, Trace};

        let required = |name| std::env::var_os(name).unwrap_or_else(|| panic!("set {name}"));
        let trace = Trace::open(std::path::Path::new(&required("QWEN_TRACE_DIR"))).unwrap();
        let model =
            Arc::new(Model::open(required("QWEN_SHARD1"), required("QWEN_SHARD2")).unwrap());
        let mapped = MappedJob::allocate().unwrap();
        let prefill = PrefillWork::allocate().unwrap();
        let pool =
            CpuPool::start_with_source(Arc::clone(&mapped), ExpertSource::Mapping(model)).unwrap();
        let pack = RowKernel::new(GgmlType::Q5K, WIDTH).unwrap();
        let mut words = [0; INPUT_BYTES / 4];

        for (index, position) in (2068..2100).enumerate() {
            let generation = index as u32 + 1;
            let mixed = trace.floats(position, Some(20), Kind::MixerFfn).unwrap();
            let routes = trace.u32s(position, Some(20), Kind::RoutingIds).unwrap();
            let expert = routes[(index * 5 + 3) % routes.len()] as u16;
            pack.encode(&mixed, &mut words).unwrap();
            let input = words.as_ptr().cast::<u8>();

            pool.activate();
            let decode = mapped.0.as_ptr();
            unsafe {
                (*decode).layer = 20;
                (*decode).n_miss = 1;
                (*decode).n_cols = 1;
                (*decode).expert[0] = expert;
                (*decode).weight[0][0] = 1.0;
                ptr::copy_nonoverlapping(
                    input,
                    ptr::addr_of_mut!((*decode).x_q8k).cast(),
                    INPUT_BYTES,
                );
                fence(Ordering::Release);
                ptr::write_volatile(ptr::addr_of_mut!((*decode).job), generation);
            }
            pool.drain();

            pool.activate_prefill(&prefill);
            let batch = prefill.mapped.as_ptr();
            unsafe {
                (*batch).layer = 20;
                (*batch).n_exp = 1;
                (*batch).n_rows = 1;
                (*batch).expert[0] = expert;
                (*batch).first[0] = 0;
                (*batch).first[1] = 1;
                ptr::copy_nonoverlapping(
                    input,
                    ptr::addr_of_mut!((*batch).x_q8k).cast(),
                    INPUT_BYTES,
                );
                fence(Ordering::Release);
                ptr::write_volatile(ptr::addr_of_mut!((*batch).job), generation);
            }
            pool.finish_prefill(false);

            unsafe {
                assert_eq!((*decode).status, 0);
                assert_eq!((*batch).status, 0);
                for lane in 0..WIDTH {
                    assert_eq!(
                        (*decode).y[0][lane].to_bits(),
                        (*batch).y[0][lane].to_bits(),
                        "position={position}, expert={expert}, lane={lane}"
                    );
                }
            }
        }
        println!("32 layer-20 pairs across decode and prefill match bit-for-bit");
    }
}
