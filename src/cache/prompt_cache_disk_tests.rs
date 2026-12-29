//! Isolated archive tests. Only the ignored 512K case uses CUDA on Windows.
use super::*;
use std::process::{self, Command};

const KEY: [u8; 32] = [7; 32];
const CAPACITY: usize = 8;
const LIMIT: u64 = 1 << 20;

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "qwenstein-cache-{}-{}-{}",
            process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn open(&self) -> Archive {
        Archive::open(&self.0, KEY, CAPACITY, 4, LIMIT).unwrap()
    }

    fn verify(&self) {
        let mut cache = self.open();
        assert_eq!(cache.records.len(), 1);
        assert_eq!(cache.usage, cache.records[0].bytes);
        let loaded = load_entry(&cache.records[0], CAPACITY, &AtomicBool::new(false)).unwrap();
        let expected = fixture(1);
        assert_eq!(loaded.ids, expected.ids);
        assert_eq!(loaded.owner, expected.owner);
        assert_eq!(loaded.points[0].state, expected.points[0].state);
        assert_eq!(loaded.history, expected.history);
        let mut read = cache.read(0, 0).unwrap().unwrap();
        assert_eq!(read.point.position, expected.ids.len());
        assert_eq!(read.point.kind, Kind::Answer);
        assert_eq!(read.point.state, expected.points[0].state);
        assert_eq!(read.ids, expected.ids);
        assert_eq!(read.owner, expected.owner);
        let mut history = Vec::new();
        read.file.read_to_end(&mut history).unwrap();
        assert_eq!(history, expected.history);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn fixture(id: u32) -> Entry {
    let ids = vec![id, 2, 3, 4];
    Entry {
        history: vec![0x35; prompt_cache::history_bytes(ids.len())],
        points: vec![Point {
            position: ids.len(),
            kind: Kind::Answer,
            state: vec![0x73; 4],
            adapt: None,
        }],
        ids,
        owner: Some("session".into()),
    }
}

#[test]
fn reopen_discards_invalid_headers_and_preserves_foreign_files() {
    let dir = Scratch::new();
    let mut cache = dir.open();
    cache.store(&fixture(1)).unwrap();
    let original = fs::read(&cache.records[0].path).unwrap();
    drop(cache);
    let foreign = ["note.tmp", "prompt-short.qwc", "prompt-other.tmp"];
    for name in foreign {
        fs::write(dir.0.join(name), b"keep").unwrap();
    }
    let path = dir.0.join(format!("prompt-{}.qwc", "a".repeat(64)));
    for mutation in ["header", "payload", "version", "key", "length", "metadata"] {
        let mut bytes = original.clone();
        match mutation {
            "header" => bytes.truncate(HEADER as usize - 1),
            "payload" => bytes.truncate(bytes.len() - 1),
            "version" => bytes[7] ^= 1,
            "key" => bytes[8] ^= 1,
            "length" => bytes[72] ^= 1,
            "metadata" => bytes[80..84].copy_from_slice(&u32::MAX.to_le_bytes()),
            _ => unreachable!(),
        }
        fs::write(&path, bytes).unwrap();
        dir.verify();
        assert!(!path.try_exists().unwrap(), "{mutation}");
    }
    for name in foreign {
        assert_eq!(fs::read(dir.0.join(name)).unwrap(), b"keep");
    }
}

#[test]
fn checksum_failure_blocks_preload_and_restore() {
    let dir = Scratch::new();
    for header in [true, false] {
        let mut cache = dir.open();
        cache.store(&fixture(1)).unwrap();
        let path = cache.records[0].path.clone();
        drop(cache);
        let mut bytes = fs::read(&path).unwrap();
        let offset = if header { 40 } else { bytes.len() - 1 };
        bytes[offset] ^= 1;
        fs::write(&path, bytes).unwrap();
        let mut cache = dir.open();
        let error = load_entry(&cache.records[0], CAPACITY, &AtomicBool::new(false));
        assert!(matches!(error, Err(e) if e.kind() == io::ErrorKind::InvalidData));
        assert!(cache.read(0, 0).unwrap().is_none());
        assert_eq!(cache.usage, 0);
        assert!(cache.records.is_empty());
        assert!(!path.try_exists().unwrap());
    }
    dir.open().store(&fixture(1)).unwrap();
    dir.verify();
}

#[test]
fn replacement_after_indexing_cannot_restore_another_record() {
    let dir = Scratch::new();
    let mut cache = dir.open();
    cache.store(&fixture(1)).unwrap();
    cache.store(&fixture(2)).unwrap();
    let original = &cache.records[0];
    let replaced = &cache.records[1];
    assert_eq!(original.bytes, replaced.bytes);
    fs::remove_file(&replaced.path).unwrap();
    fs::copy(&original.path, &replaced.path).unwrap();
    assert!(load_entry(replaced, CAPACITY, &AtomicBool::new(false)).is_err());
    assert!(cache.read(1, 0).unwrap().is_none());
    assert_eq!(cache.usage, cache.records[0].bytes);
    drop(cache);
    dir.verify();
}

#[test]
fn short_full_and_cancelled_writes_do_not_publish() {
    let dir = Scratch::new();
    let mut cache = dir.open();
    cache.store(&fixture(1)).unwrap();
    let pending = fixture(2);
    let bytes = cache.usage;
    for fault in [
        io::ErrorKind::InvalidData,
        io::ErrorKind::StorageFull,
        io::ErrorKind::Interrupted,
    ] {
        let cancel = AtomicBool::new(false);
        let result =
            cache
                .target
                .stage_record(&pending.ids, &pending.points, None, &cancel, |file| {
                    file.write_all(&pending.history[..3])?;
                    match fault {
                        io::ErrorKind::StorageFull => return Err(fault.into()),
                        io::ErrorKind::Interrupted => cancel.store(true, Ordering::Relaxed),
                        _ => {}
                    }
                    Ok(())
                });
        assert!(matches!(result, Err(e) if e.kind() == fault));
        assert_eq!(cache.usage, bytes);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    }
    drop(cache);
    dir.verify();
}

#[test]
fn process_exit_before_publish_preserves_previous_entry() {
    const CHILD: &str = "QWENSTEIN_TEST_UNPUBLISHED_CHILD";
    if let Some(path) = std::env::var_os(CHILD) {
        let root = PathBuf::from(path);
        assert_eq!(root.parent().unwrap(), std::env::temp_dir());
        assert!(
            root.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("qwenstein-cache-")
        );
        let target = ArchiveTarget {
            root,
            key: KEY,
            capacity: CAPACITY,
            state_bytes: 4,
            limit: LIMIT,
        };
        let entry = fixture(2);
        let _staged = target
            .stage_record(
                &entry.ids,
                &entry.points,
                None,
                &AtomicBool::new(false),
                |file| file.write_all(&entry.history),
            )
            .unwrap()
            .unwrap();
        // Exit after sync, deliberately bypassing StagedRecord::drop.
        process::exit(73);
    }
    let dir = Scratch::new();
    dir.open().store(&fixture(1)).unwrap();
    let test = concat!(
        module_path!(),
        "::process_exit_before_publish_preserves_previous_entry"
    );
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            test.split_once("::").unwrap().1,
            "--exact",
            "--test-threads=1",
        ])
        .env(CHILD, &dir.0)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(73), "{output:?}");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 3);
    dir.verify();
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
}

#[test]
fn incompatible_identity_and_state_size_force_cold_open() {
    let dir = Scratch::new();
    let entry = fixture(1);
    for (key, size) in [([8; 32], 4), (KEY, 5)] {
        dir.open().store(&entry).unwrap();
        let cache = Archive::open(&dir.0, key, CAPACITY, size, LIMIT).unwrap();
        assert!(cache.records.is_empty());
        assert_eq!(cache.usage, 0);
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }
    // Only Windows can compute the production identity from the loaded backend.
    #[cfg(windows)]
    {
        let profile = dir.0.join("profile");
        let policy = json!({"capacity": CAPACITY});
        fs::write(&profile, b"original").unwrap();
        let original = key(&policy, ["one", "two"], &profile).unwrap();
        println!("disk cache identity: {original:02x?}");
        assert_eq!(original, key(&policy, ["one", "two"], &profile).unwrap());
        assert_ne!(original, key(&policy, ["one", "new"], &profile).unwrap());
        assert_ne!(
            original,
            key(&json!({"capacity": 16}), ["one", "two"], &profile).unwrap()
        );
        fs::write(&profile, b"modified").unwrap();
        assert_ne!(original, key(&policy, ["one", "two"], &profile).unwrap());
    }
    dir.open().store(&entry).unwrap();
    dir.verify();
}

// The archive interleaves KV and index per layer. Device storage instead holds
// all KV layers followed by all index layers. Check the permutation independently.
const LONG_IDS: usize = 524_288;
const LONG_BYTES: usize = 5_760 << 20;

fn history_pattern(offset: usize, data: &mut [u8]) {
    const KV: usize = 544 << 20;
    const INDEX: usize = 32 << 20;
    assert!(offset.is_multiple_of(8) && data.len().is_multiple_of(8));
    for (i, bytes) in data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let pos = offset + i * 8;
        let layer = pos / (KV + INDEX);
        let within = pos % (KV + INDEX);
        let device = if within < KV {
            layer * KV + within
        } else {
            10 * KV + layer * INDEX + within - KV
        };
        let word = (device as u64 / 8 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        bytes.copy_from_slice(&word.to_le_bytes());
    }
}

#[cfg(windows)]
fn device_history(save: bool, transfer: impl FnMut(&mut [u8]) -> io::Result<()>) -> io::Result<()> {
    use super::super::{Context, ffi, status};
    let mut raw = std::ptr::null_mut();
    status(
        unsafe { ffi::qw_test_history_open(i32::from(save), &mut raw) },
        "open isolated KV/index storage",
    )?;
    // Only the history transfer and cleanup operations use this minimal context.
    let ctx = Context(std::ptr::NonNull::new(raw).unwrap(), None);
    let staging = prompt_cache::Staging::for_context(ctx.0.as_ptr(), 256 << 20)?.unwrap();
    staging.stream_history(ctx.0.as_ptr(), save, LONG_IDS, transfer)?;
    if !save {
        status(
            unsafe { ffi::qw_test_history_verify(ctx.0.as_ptr()) },
            "compare restored device bytes",
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires 8 GiB free temporary disk space and an exclusive GPU on Windows"]
fn history_512k_round_trip() -> io::Result<()> {
    let dir = Scratch::new();
    #[cfg(windows)]
    assert!(
        volume_free(&dir.0)? >= 8 << 30,
        "insufficient temporary disk space"
    );
    assert_eq!(prompt_cache::history_bytes(LONG_IDS), LONG_BYTES);
    let open = || Archive::open(&dir.0, KEY, LONG_IDS, 4, 6 << 30);
    let ids: Vec<_> = (0..LONG_IDS).map(|i| (i % 100_003) as u32).collect();
    let point = Point {
        position: LONG_IDS,
        kind: Kind::Answer,
        state: vec![1, 3, 5, 7],
        adapt: None,
    };
    let mut cache = open()?;
    let mut expected = vec![0; 4 << 20];
    cache.write_record(&ids, std::slice::from_ref(&point), Some("512k"), |file| {
        #[cfg(windows)]
        device_history(true, |bytes| file.write_all(bytes))?;
        #[cfg(not(windows))]
        for offset in (0..LONG_BYTES).step_by(expected.len()) {
            history_pattern(offset, &mut expected);
            file.write_all(&expected)?;
        }
        Ok(())
    })?;
    assert_eq!(cache.records.len(), 1);
    drop(cache);

    let mut cache = open()?;
    assert_eq!(cache.records.len(), 1);
    let path = cache.records[0].path.clone();
    let mut record = cache.read(0, 0)?.expect("missing or invalid 512K record");
    assert_eq!(record.ids, ids);
    assert_eq!(record.point.position, LONG_IDS);
    assert_eq!(record.point.state, point.state);
    assert_eq!(record.owner.as_deref(), Some("512k"));
    let start = record.file.stream_position()?;
    assert_eq!(record.file.metadata()?.len(), start + LONG_BYTES as u64);
    let mut offset = 0;
    let mut receive = |data: &mut [u8]| -> io::Result<()> {
        record.file.read_exact(data)?;
        for chunk in data.chunks(expected.len()) {
            let reference = &mut expected[..chunk.len()];
            history_pattern(offset, reference);
            if chunk != reference {
                let first = chunk
                    .iter()
                    .zip(reference)
                    .position(|(a, b)| *a != *b)
                    .unwrap();
                return Err(io::Error::other(format!(
                    "history mismatch at byte {}",
                    offset + first
                )));
            }
            offset += chunk.len();
        }
        Ok(())
    };
    #[cfg(windows)]
    device_history(false, &mut receive)?;
    #[cfg(not(windows))]
    {
        let mut data = vec![0; 3 << 20];
        for _ in 0..LONG_BYTES / data.len() {
            receive(&mut data)?;
        }
    }
    assert_eq!(offset, LONG_BYTES);
    assert_eq!(record.file.read(&mut [0])?, 0);
    drop(record);

    // The checksum must cover data beyond the 32-bit file-offset boundary.
    let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
    let at = start + (1u64 << 32) + 17;
    file.seek(SeekFrom::Start(at))?;
    let mut byte = [0];
    file.read_exact(&mut byte)?;
    file.seek(SeekFrom::Start(at))?;
    file.write_all(&[byte[0] ^ 1])?;
    file.sync_all()?;
    drop(file);
    assert!(cache.read(0, 0)?.is_none());
    assert!(!path.try_exists()?);
    println!(
        "qwenstein test evidence {}",
        json!({"history_bytes": offset, "corruption_rejected": true, "device_round_trip": cfg!(windows)})
    );
    Ok(())
}
