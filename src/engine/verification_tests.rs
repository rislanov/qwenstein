use super::*;
use std::sync::Mutex;

#[test]
fn logical_bytes_and_output() {
    for n in [1, 4095, 4096, 4097, 4194303, 4194304, 4194305] {
        let mut count = 0;
        let digest = hash_chunks(
            n,
            |buf, offset| {
                assert_eq!(buf.len() % 4096, 0);
                buf.fill(3);
                Ok(buf.len().min((n - offset) as usize))
            },
            |bytes| count = bytes,
        )
        .unwrap();
        assert_eq!(count, n);
        assert_eq!(digest, format!("{:x}", Sha256::digest(vec![3; n as usize])));
    }
    for error in [Ok(1), Err(io::Error::from(io::ErrorKind::Interrupted))] {
        let mut result = Some(error);
        assert!(hash_chunks(10, |_, _| result.take().unwrap(), |_| panic!()).is_err());
    }
    assert!(!past_change_tick(u64::MAX));
    let mut hit = Display::new(Vec::new(), true);
    hit.event(0, 30, 0, "hit");
    assert_eq!(hit.out, b"GGUF verification cache hit (0 bytes hashed)\n");
    for terminal in [false, true] {
        let mut log = Display::new(Vec::new(), terminal);
        log.event(0, 10, 0, "checking");
        log.event(1, 20, 0, "checking");
        log.last -= std::time::Duration::from_secs(1);
        for n in 1..=10 {
            log.event(0, 10, n, "hashing");
        }
        log.event(0, 10, 10, "verified");
        log.event(1, 20, 0, "failed");
        let s = String::from_utf8(log.out).unwrap();
        assert_eq!(s.matches('\r').count(), usize::from(terminal));
        assert!(s.ends_with('\n') && !s.contains('\x1b'));
        if !terminal {
            assert_eq!(s.lines().count(), 4);
        }
    }
}

#[test]
fn digest_failure_joins_workers() {
    let events = Mutex::new(vec![]);
    let result = check_pair(
        [(1, "bad"), (2, "good")],
        |i, _| {
            if i == 1 {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            Ok("good".into())
        },
        &|i, _, _, state| events.lock().unwrap().push((i, state)),
    );
    assert!(result.is_err());
    let events = events.into_inner().unwrap();
    assert!(events.contains(&(0, "invalid")) && events.contains(&(1, "verified")));
    assert!(!events.contains(&(0, "verified")));
}

#[test]
fn restored_mtime_does_not_restore_identity() {
    let path = std::env::temp_dir().join(format!("gguf-edit-{}", std::process::id()));
    fs::write(&path, b"before").unwrap();
    let stamp = path.metadata().unwrap().modified().unwrap();
    let identity = || file_identity(&File::open(&path).unwrap()).unwrap();
    let before = identity();
    std::thread::sleep(Duration::from_millis(25));
    fs::write(&path, b"edited").unwrap();
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(stamp)
        .unwrap();
    let edited = identity();
    let replacement = path.with_extension("replacement");
    fs::write(&replacement, b"before").unwrap();
    File::options()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_modified(stamp)
        .unwrap();
    fs::rename(&replacement, &path).unwrap();
    let replaced = identity();
    fs::remove_file(path).unwrap();
    assert_ne!(before["file_id"], replaced["file_id"]);
    assert_eq!(before["mtime_100ns"], edited["mtime_100ns"]);
    assert_ne!(before, edited);
}

#[test]
fn guarded_promotion() {
    use super::super::windows::*;
    let dir = std::env::temp_dir().join(format!("gguf проба {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let part = dir.join("first.part");
    let dest = dir.join("first");
    fs::write(&part, b"abc").unwrap();
    let held = open_part(&part).unwrap();
    assert!(fs::write(&part, b"bad").is_err());
    assert!(fs::remove_file(&part).is_err());
    assert!(fs::rename(&part, &dest).is_err());
    let digest = hash_chunks(3, |buf, at| held.seek_read(buf, at), |_| {}).unwrap();
    assert_eq!(digest, format!("{:x}", Sha256::digest(b"abc")));
    fs::write(&dest, b"occupied").unwrap();
    assert_eq!(
        promote(&held, &dest).unwrap_err().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&dest).unwrap(), b"occupied");
    fs::remove_file(&dest).unwrap();
    promote(&held, &dest).unwrap();
    let identity = file_identity(&held).unwrap();
    drop(held);
    assert_eq!(
        identity,
        file_identity(&File::open(&dest).unwrap()).unwrap()
    );
    // Exercise every alignment of the last UTF-16 code unit in FILE_RENAME_INFO.
    for n in 1..=16 {
        let target = dir.join("x".repeat(n));
        fs::write(&part, b"abc").unwrap();
        let guard = open_part(&part).unwrap();
        promote(&guard, &target).unwrap();
        drop(guard);
        assert_eq!(fs::read(target).unwrap(), b"abc");
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn locked_contract() {
    let mut lock: Value = serde_json::from_str(LOCK).unwrap();
    assert!(check_contract(&lock).is_ok());
    for key in ["path", "size", "sha256", "purpose"] {
        let mut bad = lock.clone();
        bad["files"][0][key] = json!("bogus");
        assert!(check_contract(&bad).is_err());
    }
    lock["files"].as_array_mut().unwrap().swap(0, 1);
    assert!(check_contract(&lock).is_err());
}

#[test]
fn handoff() {
    // Real stderr writes bypass libtest capture. Keep diagnostics separate
    // from the single result line consumed by the Level 0 inventory.
    if std::env::var_os("QW_HANDOFF_TEST").is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env("QW_HANDOFF_TEST", "1")
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{child:?}"
        );
        let stderr = String::from_utf8(child.stderr).unwrap();
        assert!(stderr.contains("verified (3/3 bytes)") && stderr.contains("failed (3/3 bytes)"));
        assert!(!stderr.contains(['\r', '\x1b']));
        return;
    }
    use std::os::windows::fs::OpenOptionsExt;
    let sha = format!("{:x}", Sha256::digest(b"abc"));
    let pins = [(3, sha.as_str()); 2];
    let open = |p: &Path| File::options().read(true).share_mode(1).open(p).unwrap();
    if let Some(dir) = std::env::var_os("QW_TEST_CHILD_DIR") {
        let dir = PathBuf::from(dir);
        if std::env::var_os("QW_INTERRUPT_RECEIPT").is_some() {
            write_receipt(&dir.join("verified.json"), &json!({"incomplete":true})).unwrap();
            panic!("expected interrupted publication");
        }
        let pair = [open(&dir.join("one")), open(&dir.join("two"))];
        assert!(server(pair.each_ref(), pins, Some(&dir.join("verified.json"))).unwrap());
        return;
    }
    let dir = std::env::temp_dir().join(format!("gguf тест {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let paths = [dir.join("one"), dir.join("two")];
    let receipt = dir.join("verified.json");
    let run = || download(&paths, pins, Some(&receipt));
    let serve = || {
        let pair = paths.each_ref().map(|p| open(p));
        server(pair.each_ref(), pins, Some(&receipt))
    };
    let part = dir.join("two.part");
    fs::write(dir.join("one.part"), b"abc").unwrap();
    fs::write(&part, b"bad").unwrap();
    assert!(run().is_err());
    assert!(!paths[0].exists() && !receipt.exists());
    fs::write(&part, b"abc").unwrap();
    let writer = File::options().write(true).open(&part).unwrap();
    assert!(run().unwrap_err().to_string().contains("busy"));
    drop(writer);
    let conflict = download_with(&paths, pins, Some(&receipt), |file, dest| {
        if dest == paths[1] {
            fs::write(dest, b"occupied")?;
        }
        super::super::windows::promote(file, dest)
    })
    .unwrap_err();
    assert_eq!(conflict.kind(), io::ErrorKind::AlreadyExists);
    assert!(paths[0].exists() && part.exists() && !receipt.exists());
    assert_eq!(fs::read(&paths[1]).unwrap(), b"occupied");
    fs::remove_file(&paths[1]).unwrap();
    for round in 0..2 {
        if round == 1 {
            fs::rename(&paths[0], dir.join("one.part")).unwrap();
        }
        run().unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env("QW_TEST_CHILD_DIR", &dir)
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{child:?}"
        );
        fs::rename(&paths[1], &part).unwrap();
    }
    run().unwrap();
    let stamp = paths[0].metadata().unwrap().modified().unwrap();
    let copy = dir.join("copy");
    fs::write(&copy, b"abc").unwrap();
    File::options()
        .write(true)
        .open(&copy)
        .unwrap()
        .set_modified(stamp)
        .unwrap();
    fs::rename(&copy, &paths[0]).unwrap();
    assert!(!serve().unwrap());
    fs::write(&paths[0], b"bad").unwrap();
    File::options()
        .write(true)
        .open(&paths[0])
        .unwrap()
        .set_modified(stamp)
        .unwrap();
    assert!(serve().is_err());
    fs::write(&paths[0], b"abc").unwrap();
    let interrupted = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", std::thread::current().name().unwrap()])
        .env("QW_TEST_CHILD_DIR", &dir)
        .env("QW_INTERRUPT_RECEIPT", "1")
        .output()
        .unwrap();
    assert_eq!(interrupted.status.code(), Some(77));
    assert!(!receipt.exists());
    assert!(
        dir.read_dir()
            .unwrap()
            .flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "tmp"))
    );
    assert!(!serve().unwrap());
    let valid: Value = serde_json::from_slice(&fs::read(&receipt).unwrap()).unwrap();
    for key in ["version", "pinned_sha256", "shards"] {
        let mut bad = valid.clone();
        bad.as_object_mut().unwrap().remove(key);
        fs::write(&receipt, bad.to_string()).unwrap();
        assert!(!serve().unwrap());
    }
    fs::write(&receipt, b"{").unwrap();
    assert!(!serve().unwrap());
    assert!(serve().unwrap());
    for bad in [b"bad".as_slice(), b"x"] {
        fs::write(&paths[0], bad).unwrap();
        let lock = open(&receipt);
        assert!(run().unwrap_err().to_string().contains("stale"));
        drop(lock);
        assert!(run().is_err() && !receipt.exists());
        assert!(serve().is_err());
        fs::write(&paths[0], b"abc").unwrap();
        assert!(!serve().unwrap());
    }
    fs::remove_file(&receipt).unwrap();
    fs::create_dir(&receipt).unwrap();
    run().unwrap();
    assert!(!serve().unwrap());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn powershell_downloader() {
    let child = std::process::Command::new("python")
        .args(["-I", "-B", "tests/download_model.py"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
}

#[test]
fn reject_lengths_before_hashing() {
    if std::env::var_os("QW_SIZE_TEST").is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env("QW_SIZE_TEST", "1")
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{child:?}"
        );
        assert!(child.stderr.is_empty(), "unexpected hash events: {child:?}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("gguf-size-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let paths = [dir.join("a"), dir.join("b")];
    let receipt = dir.join("verified.json");
    let sha = format!("{:x}", Sha256::digest(b"abc"));
    let pins = [(3, sha.as_str()); 2];
    for i in 0..2 {
        fs::write(&paths[i], b"x").unwrap();
        fs::write(&paths[1 - i], b"abc").unwrap();
        for native in [false, true] {
            fs::write(&receipt, b"old").unwrap();
            let error = if native {
                download(&paths, pins, Some(&receipt)).unwrap_err()
            } else {
                let pair = paths.each_ref().map(|p| File::open(p).unwrap());
                server(pair.each_ref(), pins, Some(&receipt)).unwrap_err()
            };
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains(&format!("shard {}", i + 1)));
            assert!(!receipt.exists());
        }
    }
    fs::rename(&paths[1], dir.join("b.part")).unwrap();
    fs::write(&receipt, b"old").unwrap();
    assert!(download(&paths, pins, Some(&receipt)).is_err());
    assert!(receipt.exists());
    fs::write(&paths[0], b"x").unwrap();
    assert!(download(&paths, pins, Some(&receipt)).is_err());
    assert!(!receipt.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn native_downloader() {
    if std::env::var_os("QW_DOWNLOAD_TEST").is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env("QW_DOWNLOAD_TEST", "1")
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "{child:?}"
        );
        return;
    }
    use std::os::windows::fs::OpenOptionsExt;
    let dir = std::env::temp_dir().join(format!("gguf загрузка {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let paths = [dir.join("a.gguf"), dir.join("b.gguf")];
    let parts = [dir.join("a.gguf.part"), dir.join("b.gguf.part")];
    let cache = dir.join("verified.json");
    let sha = format!("{:x}", Sha256::digest(b"abc"));
    let pins = [(3, sha.as_str()); 2];
    let offline = || {
        downloader::prepare(&dir, &paths, pins, Some(&cache), |_, _, _| {
            panic!("unexpected transfer")
        })
    };

    let lock = File::options()
        .write(true)
        .create_new(true)
        .share_mode(0)
        .open(dir.join(".qwenstein-download.lock"))
        .unwrap();
    assert!(offline().is_err());
    drop(lock);
    fs::write(&paths[1], b"x").unwrap();
    fs::write(&cache, b"old").unwrap();
    assert!(offline().is_err() && !cache.exists());
    fs::remove_file(&paths[1]).unwrap();
    fs::write(&parts[1], b"oversize").unwrap();
    assert!(offline().is_err());
    fs::remove_file(&parts[1]).unwrap();
    let other = dir.join("unrelated");
    fs::write(&other, b"a").unwrap();
    fs::hard_link(&other, &parts[1]).unwrap();
    assert!(offline().is_err());
    assert_eq!(fs::read(&other).unwrap(), b"a");
    fs::remove_file(&parts[1]).unwrap();

    let interrupted = downloader::prepare(&dir, &paths, pins, Some(&cache), |i, file, offset| {
        assert_eq!(offset, 0);
        if i == 0 {
            return file.write_all(b"abc");
        }
        file.write_all(b"a")?;
        Err(io::Error::other("interrupted"))
    });
    assert!(interrupted.unwrap_err().to_string().contains("interrupted"));
    assert!(paths.iter().all(|p| !p.exists()));
    assert_eq!(fs::read(&parts[1]).unwrap(), b"a");
    downloader::prepare(&dir, &paths, pins, Some(&cache), |i, file, offset| {
        assert_eq!((i, offset), (1, 1));
        file.write_all(b"bc")
    })
    .unwrap();
    assert!(paths.iter().all(|p| fs::read(p).unwrap() == b"abc"));
    assert!(parts.iter().all(|p| !p.exists()));
    offline().unwrap();
    fs::rename(&paths[0], &parts[0]).unwrap();
    fs::write(&parts[0], b"bad").unwrap();
    assert!(offline().is_err() && !paths[0].exists());
    assert_eq!(fs::read(&paths[1]).unwrap(), b"abc");
    fs::write(&parts[0], b"abc").unwrap();
    offline().unwrap();
    for i in 0..2 {
        fs::rename(&paths[i], &parts[i]).unwrap();
    }
    offline().unwrap();
    assert!(paths.iter().all(|p| fs::read(p).unwrap() == b"abc"));
    assert!(parts.iter().all(|p| !p.exists()));
    fs::remove_dir_all(dir).unwrap();
}
