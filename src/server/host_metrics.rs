//! The HTTP thread is the only client of this sampler. Neither OS calls nor
//! pipe reads take the inference snapshot lock.
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Write},
    path::{Component, Path, Prefix},
    process::{Command, Stdio},
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    time::{Duration, Instant},
};

const INTERVAL: Duration = Duration::from_secs(1);
const EXPIRE: Duration = Duration::from_secs(3);
type Counters = [Option<u64>; 7];

pub(super) fn volume(path: &Path) -> Option<char> {
    let absolute = std::path::absolute(path).ok()?;
    let Component::Prefix(prefix) = absolute.components().next()? else {
        return None;
    };
    match prefix.kind() {
        Prefix::Disk(d) | Prefix::VerbatimDisk(d) => Some(char::from(d.to_ascii_uppercase())),
        _ => None,
    }
}

pub(super) struct Sampler {
    requests: SyncSender<Instant>,
    replies: Receiver<(Instant, Counters)>,
    last_request: Option<Instant>,
    last_sample: Option<(Instant, Counters)>,
    drive: Option<char>,
}

impl Sampler {
    pub(super) fn start(drive: Option<char>) -> Option<Self> {
        if std::env::var_os("QWENSTEIN_LIVE_HARDWARE").as_deref() == Some("0".as_ref()) {
            return None;
        }
        let (requests, input) = sync_channel(1);
        let (output, replies) = sync_channel(1);
        std::thread::Builder::new()
            .name("host-readings".into())
            .spawn(move || {
                if let Err(error) = collect(drive, input, output) {
                    eprintln!("qwenstein host counters unavailable: {error}");
                }
            })
            .ok()?;
        Some(Self {
            requests,
            replies,
            drive,
            last_request: None,
            last_sample: None,
        })
    }

    pub(super) fn read(&mut self) -> Value {
        if let Ok(sample) = self.replies.try_recv() {
            self.last_sample = Some(sample);
        }
        if self
            .last_request
            .is_none_or(|when| when.elapsed() >= INTERVAL)
        {
            let now = Instant::now();
            let _ = self.requests.try_send(now);
            self.last_request = Some(now);
        }
        let Some((when, [cpu, gpu, rx, tx, read, write, short])) = self.last_sample else {
            return Value::Null;
        };
        if when.elapsed() >= EXPIRE {
            return Value::Null;
        }
        json!({
            "cpu": cpu.filter(|v| *v <= 100), "gpu": gpu.filter(|v| *v <= 100),
            "rx": rx, "tx": tx, "read": read, "write": write,
            "short": short == Some(1), "drive": self.drive,
        })
    }
}

fn collect(
    drive: Option<char>,
    input: Receiver<Instant>,
    output: SyncSender<(Instant, Counters)>,
) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    let exe = std::env::current_exe()?.with_file_name("qwenstein-host.exe");
    let mut child = Command::new(exe)
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .arg(drive.unwrap_or('-').to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let result = (|| {
        for when in input {
            if when.elapsed() >= INTERVAL {
                continue;
            }
            child.stdin.as_mut().unwrap().write_all(b".")?;
            let line = lines.next().ok_or(io::ErrorKind::UnexpectedEof)??;
            let values = serde_json::from_str(&line)?;
            let _ = output.try_send((when, values));
        }
        Ok(())
    })();
    let _ = child.kill();
    let _ = child.wait();
    result
}

#[cfg(test)]
#[test]
fn shared_snapshot_expires_and_preserves_independent_counter_gaps() {
    let (requests, work) = sync_channel(1);
    let (results, replies) = sync_channel(1);
    let mut sampler = Sampler {
        requests,
        replies,
        drive: Some('D'),
        last_request: None,
        last_sample: None,
    };
    assert!(sampler.read().is_null());
    let requested = work.try_recv().unwrap();
    let counters = [Some(101), Some(0), Some(12), None, None, Some(7), Some(1)];
    results.send((requested, counters)).unwrap();
    let sample = sampler.read();
    assert!(work.try_recv().is_err());
    assert!(sample["cpu"].is_null());
    assert_eq!(sample["gpu"], 0);
    assert_eq!(sample["drive"], "D");
    assert_eq!(sample["short"], true);
    assert_eq!(sample["write"], 7);
    sampler.last_sample = Some((Instant::now() - EXPIRE, counters));
    assert!(sampler.read().is_null());
}
