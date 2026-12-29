use super::*;
use std::ffi::c_void;

unsafe extern "C" {
    fn qw_cache_staging(buffer: *mut *mut c_void, bytes: usize) -> i32;
    fn qw_cache_state_bytes(ctx: *const c_void) -> usize;
    fn qw_cache_state(
        ctx: *mut c_void,
        save: i32,
        position: u32,
        bytes: *mut u8,
        length: usize,
        staging: *mut c_void,
        staging_bytes: usize,
    ) -> i32;
    #[cfg(not(all(test, feature = "ci-stubs")))]
    fn qw_cache_history_bytes(position: u32) -> usize;
    fn qw_cache_history(
        ctx: *mut c_void,
        save: i32,
        position: u32,
        bytes: *mut u8,
        length: usize,
        staging: *mut c_void,
        staging_bytes: usize,
        stream: Option<unsafe extern "C" fn(*mut c_void, *mut u8, usize) -> i32>,
        user: *mut c_void,
    ) -> i32;
}

#[cfg(not(all(test, feature = "ci-stubs")))]
pub(super) fn history_bytes(position: usize) -> usize {
    unsafe { qw_cache_history_bytes(position as u32) }
}

#[cfg(all(test, feature = "ci-stubs"))]
pub(super) fn history_bytes(position: usize) -> usize {
    cache_history_layout_bytes(position as u32)
}

#[cfg(all(test, any(windows, feature = "ci-stubs")))]
fn cache_history_layout_bytes(position: u32) -> usize {
    // This CPU-only mirror is checked against native/cuda/src/checkpoint.cu on Windows.
    // The layout constants are defined in native/cuda/src/qsa.cuh and ggml-common.h.
    const QSA_LAYERS: usize = 10;
    const KV_BLOCKS: usize = 2 * 256 / 32;
    const Q8_BLOCK: usize = size_of::<u16>() + 32;
    const INDEX_STRIDE: usize = 128 * size_of::<u16>();
    const POOL: u32 = 4;
    QSA_LAYERS
        * (2 * position as usize * KV_BLOCKS * Q8_BLOCK + (position / POOL) as usize * INDEX_STRIDE)
}

pub(super) struct Staging {
    ptr: NonNull<c_void>,
    bytes: usize,
}

impl Staging {
    #[cfg(test)]
    pub(super) fn for_ram_policy_test() -> Self {
        // Budget and selection tests do not transfer snapshots.
        Self {
            ptr: NonNull::dangling(),
            bytes: 0,
        }
    }

    fn new(bytes: usize) -> io::Result<Self> {
        let mut ptr = ptr::null_mut();
        status(
            unsafe { qw_cache_staging(&mut ptr, bytes) },
            "allocate cache staging",
        )?;
        unsafe { ptr.cast::<u8>().write_bytes(0, bytes) };
        Ok(Self {
            ptr: NonNull::new(ptr).expect("successful staging allocation"),
            bytes,
        })
    }

    pub(super) fn for_context(ctx: *mut c_void, limit: usize) -> io::Result<Option<Self>> {
        let bytes = unsafe { qw_cache_state_bytes(ctx) };
        if limit < bytes || bytes > 256 * (1 << 20) {
            return Ok(None);
        }
        Self::new(bytes).map(Some)
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn save(&self, ctx: *mut c_void, position: usize) -> io::Result<Vec<u8>> {
        let length = self.bytes;
        let mut data = Vec::new();
        data.try_reserve_exact(length).map_err(io::Error::other)?;
        status(
            unsafe {
                qw_cache_state(
                    ctx,
                    1,
                    position as u32,
                    data.as_mut_ptr(),
                    length,
                    self.ptr.as_ptr(),
                    length,
                )
            },
            "save prompt cache state",
        )?;
        // Native initialization completes before it returns success.
        unsafe { data.set_len(length) };
        Ok(data)
    }

    pub(super) fn load(&self, ctx: *mut c_void, position: usize, data: &[u8]) -> io::Result<()> {
        status(
            unsafe {
                qw_cache_state(
                    ctx,
                    0,
                    position as u32,
                    data.as_ptr().cast_mut(),
                    data.len(),
                    self.ptr.as_ptr(),
                    self.bytes,
                )
            },
            "restore prompt cache state",
        )
    }

    pub(super) fn save_history(&self, ctx: *mut c_void, position: usize) -> io::Result<Vec<u8>> {
        let length = history_bytes(position);
        let mut data = Vec::new();
        data.try_reserve_exact(length).map_err(io::Error::other)?;
        status(
            unsafe {
                qw_cache_history(
                    ctx,
                    1,
                    position as u32,
                    data.as_mut_ptr(),
                    length,
                    self.ptr.as_ptr(),
                    self.bytes,
                    None,
                    ptr::null_mut(),
                )
            },
            "save prompt cache KV and QSA index",
        )?;
        // The native copy fences each transferred range.
        unsafe { data.set_len(length) };
        Ok(data)
    }

    pub(super) fn load_history(
        &self,
        ctx: *mut c_void,
        position: usize,
        data: &[u8],
    ) -> io::Result<()> {
        status(
            unsafe {
                qw_cache_history(
                    ctx,
                    0,
                    position as u32,
                    data.as_ptr().cast_mut(),
                    data.len(),
                    self.ptr.as_ptr(),
                    self.bytes,
                    None,
                    ptr::null_mut(),
                )
            },
            "restore prompt cache KV and QSA index",
        )
    }

    pub(super) fn stream_history(
        &self,
        ctx: *mut c_void,
        save: bool,
        position: usize,
        transfer: impl FnMut(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        struct Transfer<F> {
            callback: F,
            error: Option<io::Error>,
        }
        unsafe extern "C" fn apply<F: FnMut(&mut [u8]) -> io::Result<()>>(
            user: *mut c_void,
            buffer: *mut u8,
            length: usize,
        ) -> i32 {
            let transfer = unsafe { &mut *user.cast::<Transfer<F>>() };
            let block = unsafe { slice::from_raw_parts_mut(buffer, length) };
            match panic::catch_unwind(AssertUnwindSafe(|| (transfer.callback)(block))) {
                Ok(Ok(())) => 1,
                Ok(Err(error)) => {
                    transfer.error = Some(error);
                    0
                }
                Err(_) => {
                    transfer.error = Some(io::Error::other("cache file transfer panicked"));
                    0
                }
            }
        }
        fn run<F: FnMut(&mut [u8]) -> io::Result<()>>(
            staging: &Staging,
            ctx: *mut c_void,
            save: bool,
            position: usize,
            callback: F,
        ) -> io::Result<()> {
            let mut transfer = Transfer {
                callback,
                error: None,
            };
            let code = unsafe {
                qw_cache_history(
                    ctx,
                    i32::from(save),
                    position as u32,
                    ptr::null_mut(),
                    history_bytes(position),
                    staging.ptr.as_ptr(),
                    staging.bytes,
                    Some(apply::<F>),
                    (&mut transfer as *mut Transfer<F>).cast(),
                )
            };
            if let Some(error) = transfer.error {
                return Err(error);
            }
            status(code, "stream prompt cache KV and QSA index")
        }
        run(self, ctx, save, position, transfer)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        #[cfg(test)]
        if self.bytes == 0 {
            return;
        }
        let mut ptr = self.ptr.as_ptr();
        unsafe { qw_cache_staging(&mut ptr, 0) };
    }
}

struct SharedPoint {
    position: usize,
    prior_cut: usize,
    state: Vec<u8>,
    counts: Vec<u32>,
}

pub(super) struct SharedCache {
    points: [Option<SharedPoint>; 2],
    staging: Staging,
    limit: usize,
}

impl SharedCache {
    pub(super) fn new(ctx: *mut c_void, limit: usize) -> io::Result<Option<Self>> {
        Ok(Staging::for_context(ctx, limit)?.map(|staging| Self {
            points: [None, None],
            staging,
            limit,
        }))
    }

    pub(super) fn truncate(&mut self, position: usize) {
        for point in &mut self.points {
            if point
                .as_ref()
                .is_some_and(|point| point.position > position)
            {
                *point = None;
            }
        }
    }

    pub(super) fn save(
        &mut self,
        ctx: *mut c_void,
        cuts: [usize; 2],
        position: usize,
        adaptive: bool,
    ) -> io::Result<()> {
        let index = usize::from(cuts[1] == position);
        let prior_cut = if index == 1 { cuts[0] } else { 0 };
        if self.points[index]
            .as_ref()
            .is_some_and(|point| point.position == position && point.prior_cut == prior_cut)
        {
            return Ok(());
        }
        self.points[index] = None;
        let counts = if adaptive {
            snapshot_counts(ctx)?
        } else {
            Vec::new()
        };
        let other_bytes = self.points[1 - index].as_ref().map_or(0, |point| {
            point.state.capacity() + point.counts.capacity() * size_of::<u32>()
        });
        let required = self.staging.bytes + counts.capacity() * size_of::<u32>();
        if required > self.limit {
            return Ok(());
        }
        if other_bytes + required > self.limit {
            self.points[1 - index] = None;
        }
        let state = self.staging.save(ctx, position)?;
        self.points[index] = Some(SharedPoint {
            position,
            prior_cut,
            state,
            counts,
        });
        Ok(())
    }

    pub(super) fn load(
        &self,
        ctx: *mut c_void,
        tokens: &[u32],
        prompt: &[u32],
        cuts: [usize; 2],
        create_anchor: impl FnOnce(&[u32], usize) -> io::Result<()>,
    ) -> io::Result<Option<usize>> {
        let Some(point) = self.matching_point(tokens, prompt, cuts) else {
            return Ok(None);
        };
        create_anchor(&point.counts, point.position)?;
        self.staging.load(ctx, point.position, &point.state)?;
        Ok(Some(point.position))
    }

    pub(super) fn matching_position(
        &self,
        tokens: &[u32],
        prompt: &[u32],
        cuts: [usize; 2],
    ) -> Option<usize> {
        self.matching_point(tokens, prompt, cuts)
            .map(|point| point.position)
    }

    fn matching_point(
        &self,
        tokens: &[u32],
        prompt: &[u32],
        cuts: [usize; 2],
    ) -> Option<&SharedPoint> {
        self.points.iter().rev().flatten().find(|point| {
            let boundary_matches = (point.position == cuts[0] && point.prior_cut == 0)
                || (point.position == cuts[1] && point.prior_cut == cuts[0]);
            boundary_matches
                && point.position < prompt.len()
                && tokens
                    .get(..point.position)
                    .is_some_and(|prefix| prompt.starts_with(prefix))
        })
    }
}

pub(in crate::runtime) fn cuts([tool, system]: [usize; 2]) -> [usize; 2] {
    const MIN: usize = 1024;
    let tool = if tool >= MIN { tool } else { 0 };
    let system = if system.saturating_sub(tool) >= MIN {
        system
    } else {
        0
    };
    [tool, system]
}

#[test]
fn prefix_cuts_require_a_full_segment() {
    assert_eq!(cuts([1023, 1024]), [0, 1024]);
    assert_eq!(cuts([1024, 2047]), [1024, 0]);
    assert_eq!(cuts([1024, 2048]), [1024, 2048]);
}

#[cfg(any(windows, feature = "ci-stubs"))]
#[test]
fn cache_history_layout_retains_only_complete_index_groups() {
    for (position, expected) in [
        (0, 0),
        (1, 10_880),
        (3, 32_640),
        (4, 46_080),
        (5, 56_960),
        // Last position below 4 GiB, first above it and the full 512K history.
        (372_827, 4_294_965_120),
        (372_828, 4_294_978_560),
        (524_288, 6_039_797_760),
    ] {
        assert_eq!(cache_history_layout_bytes(position), expected);
        assert_eq!(history_bytes(position as usize), expected);
    }
}

#[cfg(windows)]
#[test]
fn cache_history_layout_matches_windows_runtime_without_a_context() {
    for position in [
        0, 1, 3, 4, 5, 7, 8, 9, 4_096, 65_536, 131_072, 262_144, 524_288,
    ] {
        assert_eq!(
            cache_history_layout_bytes(position),
            history_bytes(position as usize)
        );
    }
}
