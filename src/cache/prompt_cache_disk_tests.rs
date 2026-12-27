//! File-format and publication tests. No device context or real user cache.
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
