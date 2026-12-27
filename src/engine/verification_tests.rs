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
    assert!(events.contains(&(0, "failed")) && events.contains(&(1, "verified")));
    assert!(!events.contains(&(0, "verified")));
}
