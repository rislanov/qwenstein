use super::{
    prompt_cache,
    prompt_cache_ram::{Entry, Kind, Point},
};
use crate::runtime::adapt::CacheAnchor;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    fs::{self, File, FileTimes, OpenOptions},
    io::{self, BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::SystemTime,
};

const MAGIC: &[u8; 8] = b"QWCACH\0\x01";
const HEADER: u64 = 80;
const MAX_METADATA: usize = 4 << 20;
const MAX_A2: usize = 16 << 20;

pub(super) fn key(policy: &Value, weights: [&str; 2], profile: &Path) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(MAGIC);
    hash.update(serde_json::to_vec(policy)?);
    for weight in weights {
        hash.update(weight.as_bytes());
    }
    let commit = option_env!("QWENSTEIN_BUILD_COMMIT")
        .filter(|commit| commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| io::Error::other("disk cache requires the source commit at build time"))?;
    hash.update(commit.as_bytes());
    for path in [
        std::env::current_exe()?,
        loaded_backend()?,
        profile.to_owned(),
    ] {
        io::copy(&mut File::open(path)?, &mut hash)?;
    }
    let mut flags = std::env::vars_os()
        .filter_map(|(name, value)| {
            let name = name.to_str()?.to_ascii_uppercase();
            (name.starts_with("QWENSTEIN_ENGINE_")
                && !name.starts_with("QWENSTEIN_ENGINE_CACHE_")
                // Budget requests can be ignored or resolve to the same layout.
                // Only the server's resolved plan and placement enter the key.
                && name != "QWENSTEIN_ENGINE_AUTO_VRAM"
                && name != "QWENSTEIN_ENGINE_LIB_DIR")
                .then_some((name, value))
        })
        .collect::<Vec<_>>();
    flags.sort_unstable();
    for (name, value) in flags {
        hash.update(serde_json::to_vec(&(name, value.to_string_lossy()))?);
    }
    Ok(hash.finalize().into())
}

#[cfg(windows)]
fn loaded_backend() -> io::Result<PathBuf> {
    use std::{
        ffi::{OsString, c_void},
        os::windows::ffi::OsStringExt,
    };
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetModuleFileNameW(module: *mut c_void, path: *mut u16, length: u32) -> u32;
    }
    let name = "qwenstein_backend.dll\0".encode_utf16().collect::<Vec<_>>();
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if module.is_null() {
        return Err(io::Error::last_os_error());
    }
    let mut path = vec![0; 32768];
    let length =
        unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    if length == 0 || length >= path.len() {
        return Err(io::Error::last_os_error());
    }
    Ok(PathBuf::from(OsString::from_wide(&path[..length])))
}

#[cfg(not(windows))]
fn loaded_backend() -> io::Result<PathBuf> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "disk cache requires the Windows runtime",
    ))
}

#[cfg(windows)]
pub(super) fn volume_free(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path = dir.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
    let mut available = 0;
    if unsafe {
        GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(available)
}

#[cfg(not(windows))]
pub(super) fn volume_free(_dir: &Path) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Windows disk cache required",
    ))
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid cache record")
}

fn own_name(name: &str, suffix: &str) -> bool {
    name.strip_prefix("prompt-")
        .and_then(|name| name.strip_suffix(suffix))
        .is_some_and(|stem| stem.len() == 64 && stem.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn safe_open(path: &Path, _touch: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        const GENERIC_READ: u32 = 0x8000_0000;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
        if _touch {
            options.access_mode(GENERIC_READ | FILE_WRITE_ATTRIBUTES);
        }
        let file = options.custom_flags(OPEN_REPARSE_POINT).open(path)?;
        if file.metadata()?.file_attributes() & 0x400 != 0 {
            return Err(invalid());
        }
        Ok(file)
    }
    #[cfg(not(windows))]
    {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(invalid());
        }
        options.open(path)
    }
}

pub(super) struct DiskPoint {
    pub(super) position: usize,
    pub(super) kind: Kind,
    adapt_bytes: usize,
    offset: u64,
}

pub(super) struct Index {
    path: PathBuf,
    key: [u8; 32],
    state_bytes: usize,
    pub(super) bytes: u64,
    checksum: [u8; 32],
    pub(super) ids: Vec<u32>,
    pub(super) owner: Option<String>,
    pub(super) points: Vec<DiskPoint>,
    history_at: u64,
}

fn kind_metadata(kind: Kind) -> [usize; 3] {
    match kind {
        Kind::Cut([t, s]) => [0, t, s],
        Kind::Chunk([t, s]) => [1, t, s],
        Kind::Prompt => [2, 0, 0],
        Kind::Answer => [3, 0, 0],
    }
}

fn index_record(
    path: PathBuf,
    expected: Option<(&[u8; 32], usize)>,
    capacity: usize,
) -> io::Result<Index> {
    let mut file = safe_open(&path, false)?;
    let bytes = file.metadata()?.len();
    let mut header = [0; HEADER as usize];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC
        || expected.is_some_and(|(key, _)| &header[8..40] != key)
        || u64::from_le_bytes(header[72..].try_into().unwrap()) != bytes
    {
        return Err(invalid());
    }
    let key = header[8..40].try_into().unwrap();
    let checksum = header[40..72].try_into().unwrap();
    let mut length = [0; 4];
    file.read_exact(&mut length)?;
    let length = u32::from_le_bytes(length) as usize;
    if length > MAX_METADATA {
        return Err(invalid());
    }
    let mut metadata = vec![0; length];
    file.read_exact(&mut metadata)?;
    let value: Value = serde_json::from_slice(&metadata)?;
    let ids: Vec<u32> = serde_json::from_value(value["ids"].clone())?;
    let owner: Option<String> = serde_json::from_value(value["owner"].clone())?;
    if ids.is_empty()
        || ids.len() > capacity
        || ids.iter().any(|&id| id as usize >= crate::embedding::VOCAB)
    {
        return Err(invalid());
    }
    let fields: Vec<[usize; 5]> = serde_json::from_value(value["points"].clone())?;
    if fields.is_empty() || fields.len() > 64 {
        return Err(invalid());
    }
    let mut offset = HEADER + 4 + length as u64;
    let history = prompt_cache::history_bytes(ids.len()) as u64;
    let state_bytes = match expected {
        Some((_, state_bytes)) => state_bytes,
        None => {
            let adapt = fields.iter().try_fold(0_u64, |sum, fields| {
                sum.checked_add(fields[4] as u64).ok_or_else(invalid)
            })?;
            let states = bytes
                .checked_sub(offset + history)
                .and_then(|n| n.checked_sub(adapt))
                .ok_or_else(invalid)?;
            if !states.is_multiple_of(fields.len() as u64) {
                return Err(invalid());
            }
            let size = states / fields.len() as u64;
            if size == 0 || size > 256 * (1 << 20) {
                return Err(invalid());
            }
            size as usize
        }
    };
    let mut points = Vec::with_capacity(fields.len());
    for [position, tag, t, s, adapt_bytes] in fields {
        let kind = match tag {
            0 => Kind::Cut([t, s]),
            1 => Kind::Chunk([t, s]),
            2 => Kind::Prompt,
            3 => Kind::Answer,
            _ => return Err(invalid()),
        };
        if position == 0
            || position > ids.len()
            || t > capacity
            || s > capacity
            || adapt_bytes > MAX_A2
        {
            return Err(invalid());
        }
        points.push(DiskPoint {
            position,
            kind,
            adapt_bytes,
            offset,
        });
        offset += (state_bytes + adapt_bytes) as u64;
    }
    if bytes != offset + history {
        return Err(invalid());
    }
    Ok(Index {
        path,
        key,
        state_bytes,
        bytes,
        checksum,
        ids,
        owner,
        points,
        history_at: offset,
    })
}

pub(super) struct Archive {
    root: PathBuf,
    target: ArchiveTarget,
    limit: u64,
    usage: u64,
    _lock: File,
    pub(super) records: VecDeque<Index>,
}

#[derive(Clone)]
struct ArchiveTarget {
    root: PathBuf,
    key: [u8; 32],
    capacity: usize,
    state_bytes: usize,
    limit: u64,
}

struct StagedRecord {
    record: Option<Index>,
    destination: PathBuf,
}

impl Drop for StagedRecord {
    fn drop(&mut self) {
        if let Some(record) = &self.record {
            let _ = fs::remove_file(&record.path);
        }
    }
}

fn check_cancelled(cancel: &AtomicBool) -> io::Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(io::ErrorKind::Interrupted.into())
    } else {
        Ok(())
    }
}

pub(super) struct CacheTask<T> {
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<io::Result<T>>>,
}

impl<T: Send + 'static> CacheTask<T> {
    fn spawn(
        name: &str,
        action: impl FnOnce(&AtomicBool) -> io::Result<T> + Send + 'static,
    ) -> io::Result<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&cancel);
        let worker = thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || action(&signal))?;
        Ok(Self {
            cancel,
            worker: Some(worker),
        })
    }

    pub(super) fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub(super) fn take_ready(&mut self) -> Option<io::Result<T>> {
        if !self.worker.as_ref()?.is_finished() {
            return None;
        }
        Some(
            self.worker
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("cache worker failed"))),
        )
    }
}

impl<T> Drop for CacheTask<T> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub(super) struct IdleRecord(CacheTask<Option<StagedRecord>>);

pub(crate) struct CachePreload(CacheTask<Vec<(Index, Entry)>>);

impl CachePreload {
    pub(super) fn cancel(&self) {
        self.0.cancel();
    }

    pub(super) fn take_ready(&mut self, archive: &Archive) -> Option<io::Result<Vec<Entry>>> {
        self.0.take_ready().map(|result| {
            result.map(|entries| {
                entries
                    .into_iter()
                    .filter_map(|(loaded, entry)| {
                        archive
                            .records
                            .iter()
                            .any(|index| {
                                index.path == loaded.path
                                    && index.checksum == loaded.checksum
                                    && index.key == loaded.key
                                    && index.state_bytes == loaded.state_bytes
                            })
                            .then_some(entry)
                    })
                    .collect()
            })
        })
    }
}

pub(super) fn preload(
    dir: &Path,
    capacity: usize,
    mut budget: usize,
) -> io::Result<Option<CachePreload>> {
    if budget == 0 || !dir.is_dir() {
        return Ok(None);
    }
    let root = dir.canonicalize()?;
    CacheTask::spawn("cache-preload", move |cancel| {
        let mut files = fs::read_dir(root)?.collect::<Result<Vec<_>, _>>()?;
        files.sort_by_key(|file| file.metadata().and_then(|meta| meta.modified()).ok());
        let mut entries = Vec::new();
        for file in files.into_iter().rev() {
            check_cancelled(cancel)?;
            if entries.len() == 2 {
                break;
            }
            if !file.file_type()?.is_file()
                || !own_name(&file.file_name().to_string_lossy(), ".qwc")
            {
                continue;
            }
            // Parsed metadata and allocator overhead are additional to the disk image.
            let size = (file.metadata()?.len() as usize).saturating_add(1 << 20);
            if size > budget {
                continue;
            }
            let result = index_record(file.path(), None, capacity).and_then(|index| {
                let entry = load_entry(&index, capacity, cancel)?;
                Ok((index, entry))
            });
            match result {
                Ok(entry) => {
                    budget -= size;
                    entries.push(entry);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => return Err(error),
                Err(error) => eprintln!("qwenstein could not preload a cache record: {error}"),
            }
        }
        Ok(entries)
    })
    .map(CachePreload)
    .map(Some)
}

impl IdleRecord {
    pub(super) fn cancel(&self) {
        self.0.cancel();
    }
}

impl Archive {
    pub(super) fn open(
        dir: &Path,
        key: [u8; 32],
        capacity: usize,
        state_bytes: usize,
        limit: u64,
    ) -> io::Result<Self> {
        let root = dir.canonicalize()?;
        let mut options = OpenOptions::new();
        options.create(true).truncate(false).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0).custom_flags(0x0020_0000);
        }
        let lock = options.open(root.join("prompt-cache.lock"))?;
        let mut archive = Self {
            root: root.clone(),
            target: ArchiveTarget {
                root,
                key,
                capacity,
                state_bytes,
                limit,
            },
            limit,
            usage: 0,
            _lock: lock,
            records: VecDeque::new(),
        };
        let mut candidates = fs::read_dir(&archive.root)?.collect::<Result<Vec<_>, _>>()?;
        candidates.sort_by_key(|file| file.metadata().and_then(|meta| meta.modified()).ok());
        for file in candidates {
            let name = file.file_name();
            let name = name.to_string_lossy();
            if !file.file_type()?.is_file() {
                continue;
            }
            if own_name(&name, ".tmp") {
                fs::remove_file(file.path())?;
            } else if own_name(&name, ".qwc") {
                match index_record(file.path(), Some((&key, state_bytes)), capacity) {
                    Ok(record) => {
                        archive.usage += record.bytes;
                        archive.records.push_back(record);
                    }
                    Err(_) => fs::remove_file(file.path())?,
                }
            }
        }
        archive.make_room(0)?;
        Ok(archive)
    }

    pub(super) fn limit(&self) -> u64 {
        self.limit
    }

    fn make_room(&mut self, needed: u64) -> io::Result<()> {
        while self.usage.saturating_add(needed) > self.limit {
            let oldest = self.records.front().ok_or_else(invalid)?;
            fs::remove_file(&oldest.path)?;
            self.usage -= self.records.pop_front().unwrap().bytes;
        }
        Ok(())
    }

    pub(super) fn store(&mut self, entry: &Entry) -> io::Result<()> {
        self.write_record(&entry.ids, &entry.points, entry.owner.as_deref(), |file| {
            file.write_all(&entry.history)
        })
    }

    pub(super) fn write_record(
        &mut self,
        ids: &[u32],
        points: &[Point],
        owner: Option<&str>,
        write_history: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<()> {
        let Some(staged) =
            self.target
                .stage_record(ids, points, owner, &AtomicBool::new(false), write_history)?
        else {
            return Ok(());
        };
        self.publish(staged).map(|_| ())
    }

    pub(super) fn stage_idle(&self, entry: Entry) -> io::Result<IdleRecord> {
        let target = self.target.clone();
        CacheTask::spawn("cache-write", move |cancel| {
            target.stage_record(
                &entry.ids,
                &entry.points,
                entry.owner.as_deref(),
                cancel,
                |file| file.write_all(&entry.history),
            )
        })
        .map(IdleRecord)
    }

    pub(super) fn finish_idle(&mut self, task: &mut IdleRecord) -> Option<io::Result<u64>> {
        match task.0.take_ready()? {
            Ok(Some(staged)) if !task.0.cancel.load(Ordering::Relaxed) => {
                Some(self.publish(staged))
            }
            Ok(_) => Some(Ok(0)),
            Err(error) => Some(Err(error)),
        }
    }

    fn publish(&mut self, mut staged: StagedRecord) -> io::Result<u64> {
        let record = staged.record.as_mut().unwrap();
        self.make_room(record.bytes)?;
        fs::rename(&record.path, &staged.destination)?;
        let mut record = staged.record.take().unwrap();
        record.path.clone_from(&staged.destination);
        let bytes = record.bytes;
        self.usage += bytes;
        self.records.push_back(record);
        Ok(bytes)
    }
}

fn load_entry(entry: &Index, capacity: usize, cancel: &AtomicBool) -> io::Result<Entry> {
    let file = safe_open(&entry.path, false)?;
    if file.metadata()?.len() != entry.bytes {
        return Err(invalid());
    }
    let mut file = BufReader::with_capacity(4 << 20, file);
    let mut header = [0; HEADER as usize];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC
        || header[8..40] != entry.key
        || header[40..72] != entry.checksum
        || u64::from_le_bytes(header[72..].try_into().unwrap()) != entry.bytes
    {
        return Err(invalid());
    }
    let mut hash = Sha256::new();
    let mut take = |data: &mut [u8]| -> io::Result<()> {
        for block in data.chunks_mut(4 << 20) {
            check_cancelled(cancel)?;
            file.read_exact(block)?;
            hash.update(block);
        }
        Ok(())
    };
    let first = entry.points.first().ok_or_else(invalid)?;
    let mut metadata = vec![0; (first.offset - HEADER) as usize];
    take(&mut metadata)?;
    // Check the content against the index even if the file changed between opening and use.
    let value: Value = serde_json::from_slice(&metadata[4..])?;
    if serde_json::from_value::<Vec<u32>>(value["ids"].clone())? != entry.ids
        || serde_json::from_value::<Option<String>>(value["owner"].clone())? != entry.owner
    {
        return Err(invalid());
    }
    let mut points = Vec::with_capacity(entry.points.len());
    for point in &entry.points {
        let mut state = vec![0; entry.state_bytes];
        let mut adapt = vec![0; point.adapt_bytes];
        take(&mut state)?;
        take(&mut adapt)?;
        let adapt = if adapt.is_empty() {
            None
        } else {
            Some(CacheAnchor::decode(&adapt, capacity)?)
        };
        points.push(Point {
            position: point.position,
            kind: point.kind,
            state,
            adapt,
        });
    }
    let mut history = vec![0; (entry.bytes - entry.history_at) as usize];
    take(&mut history)?;
    if hash.finalize()[..] != entry.checksum {
        return Err(invalid());
    }
    Ok(Entry {
        ids: entry.ids.clone(),
        points,
        history,
        owner: entry.owner.clone(),
    })
}

impl ArchiveTarget {
    fn stage_record(
        &self,
        ids: &[u32],
        points: &[Point],
        owner: Option<&str>,
        cancel: &AtomicBool,
        write_history: impl FnOnce(&mut dyn Write) -> io::Result<()>,
    ) -> io::Result<Option<StagedRecord>> {
        check_cancelled(cancel)?;
        let adaptive = points
            .iter()
            .map(|point| {
                point
                    .adapt
                    .as_ref()
                    .map_or_else(Vec::new, CacheAnchor::encode)
            })
            .collect::<Vec<_>>();
        let fields = points
            .iter()
            .zip(&adaptive)
            .map(|(point, data)| {
                let [tag, t, s] = kind_metadata(point.kind);
                [point.position, tag, t, s, data.len()]
            })
            .collect::<Vec<_>>();
        let metadata = serde_json::to_vec(&json!({"ids": ids, "points": fields, "owner": owner}))?;
        let length = HEADER
            + 4
            + metadata.len() as u64
            + prompt_cache::history_bytes(ids.len()) as u64
            + points
                .iter()
                .zip(&adaptive)
                .map(|(point, data)| (point.state.len() + data.len()) as u64)
                .sum::<u64>();
        if length > self.limit
            || metadata.len() > MAX_METADATA
            || adaptive.iter().any(|data| data.len() > MAX_A2)
        {
            return Ok(None);
        }
        static TEMP_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "{:x}",
            Sha256::digest(format!(
                "{:?}-{}-{sequence}",
                SystemTime::now(),
                std::process::id()
            ))
        );
        let temporary = self.root.join(format!("prompt-{name}.tmp"));
        let result = (|| {
            let mut file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temporary)?;
            file.write_all(MAGIC)?;
            file.write_all(&self.key)?;
            file.write_all(&[0; 32])?;
            file.write_all(&length.to_le_bytes())?;
            let mut writer = CheckedWriter {
                file,
                hash: Sha256::new(),
                cancel,
            };
            writer.write_all(&(metadata.len() as u32).to_le_bytes())?;
            writer.write_all(&metadata)?;
            for (point, data) in points.iter().zip(adaptive) {
                writer.write_all(&point.state)?;
                writer.write_all(&data)?;
            }
            write_history(&mut writer)?;
            check_cancelled(cancel)?;
            let checksum = writer.hash.finalize();
            let mut file = writer.file;
            file.seek(SeekFrom::Start(40))?;
            file.write_all(&checksum)?;
            file.sync_all()?;
            drop(file);
            check_cancelled(cancel)?;
            let record = index_record(
                temporary.clone(),
                Some((&self.key, self.state_bytes)),
                self.capacity,
            )?;
            let destination = self.root.join(format!("prompt-{name}.qwc"));
            Ok(Some(StagedRecord {
                record: Some(record),
                destination,
            }))
        })();
        if result.is_err() && temporary.is_file() {
            let _ = fs::remove_file(&temporary);
        }
        result
    }
}

impl Archive {
    pub(super) fn read(&mut self, record: usize, point: usize) -> io::Result<Option<DiskRead>> {
        let entry = self.records.remove(record).expect("selected disk entry");
        let result = (|| {
            let mut file =
                safe_open(&entry.path, true).or_else(|_| safe_open(&entry.path, false))?;
            let disk = index_record(
                entry.path.clone(),
                Some((&self.target.key, self.target.state_bytes)),
                self.target.capacity,
            )?;
            if disk.checksum != entry.checksum || disk.bytes != entry.bytes || disk.ids != entry.ids
            {
                return Err(invalid());
            }
            let selected = disk.points.get(point).ok_or_else(invalid)?;
            file.seek(SeekFrom::Start(HEADER))?;
            let mut hash = Sha256::new();
            io::copy(&mut BufReader::with_capacity(4 << 20, &mut file), &mut hash)?;
            if hash.finalize()[..] != disk.checksum {
                return Err(invalid());
            }
            file.seek(SeekFrom::Start(selected.offset))?;
            let mut state = vec![0; self.target.state_bytes];
            let mut adapt = vec![0; selected.adapt_bytes];
            file.read_exact(&mut state)?;
            file.read_exact(&mut adapt)?;
            let adapt = if adapt.is_empty() {
                None
            } else {
                Some(CacheAnchor::decode(&adapt, self.target.capacity)?)
            };
            let point = Point {
                position: selected.position,
                kind: selected.kind,
                state,
                adapt,
            };
            file.seek(SeekFrom::Start(disk.history_at))?;
            let _ = file.set_times(FileTimes::new().set_modified(SystemTime::now()));
            Ok::<_, io::Error>(DiskRead {
                file,
                point,
                ids: disk.ids,
                owner: disk.owner,
            })
        })();
        match result {
            Ok(loaded) => {
                self.records.push_back(entry);
                Ok(Some(loaded))
            }
            Err(error) => {
                eprintln!("qwenstein discarded an invalid cache record: {error}");
                match fs::remove_file(&entry.path) {
                    Ok(()) => self.usage -= entry.bytes,
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        self.usage -= entry.bytes
                    }
                    Err(error) => {
                        self.records.push_front(entry);
                        eprintln!("qwenstein could not remove cache record: {error}");
                    }
                }
                Ok(None)
            }
        }
    }
}

pub(super) struct DiskRead {
    pub(super) file: File,
    pub(super) point: Point,
    pub(super) ids: Vec<u32>,
    pub(super) owner: Option<String>,
}

struct CheckedWriter<'a> {
    file: File,
    hash: Sha256,
    cancel: &'a AtomicBool,
}

impl Write for CheckedWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        check_cancelled(self.cancel)?;
        let count = self.file.write(&bytes[..bytes.len().min(4 << 20)])?;
        self.hash.update(&bytes[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }

    fn write_all(&mut self, data: &[u8]) -> io::Result<()> {
        for block in data.chunks(4 << 20) {
            check_cancelled(self.cancel)?;
            self.file.write_all(block)?;
            self.hash.update(block);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires QWENSTEIN_ENGINE_CACHE_DIR inside the artifact directory"]
    fn cancelled_archive_write_leaves_only_the_lock() {
        let root =
            std::env::var_os("QWENSTEIN_ENGINE_CACHE_DIR").expect("set isolated cache test root");
        let dir = PathBuf::from(root).join(format!("cancel-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut cache = Archive::open(&dir, [0; 32], 4, 4, 1 << 24).unwrap();
        let point = Point {
            position: 1,
            kind: Kind::Answer,
            state: vec![0; 4],
            adapt: None,
        };
        let cancelled = AtomicBool::new(false);
        let result = cache
            .target
            .stage_record(&[1], &[point], None, &cancelled, |_| {
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            });
        assert!(matches!(result, Err(error) if error.kind() == io::ErrorKind::Interrupted));
        assert!(cache.records.is_empty());
        let published = cache.records.len();
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        cache.make_room(0).unwrap();
        drop(cache);
        fs::remove_file(dir.join("prompt-cache.lock")).unwrap();
        fs::remove_dir(dir).unwrap();
        println!(
            "qwenstein test evidence {}",
            json!({"fault": "cancelled_write", "published": published})
        );
    }
}

#[cfg(test)]
#[path = "prompt_cache_disk_tests.rs"]
mod offline;
