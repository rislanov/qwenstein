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
type Models = [Option<String>; 2];
type Sample = (Instant, Counters, Models);

fn model_name(line: &str) -> Option<String> {
    let name = line.trim();
    (!name.is_empty()
        && name.len() <= 96
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b" ._()+@-".contains(&c)))
    .then(|| name.to_owned())
}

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
    replies: Receiver<Sample>,
    last_request: Option<Instant>,
    last_sample: Option<Sample>,
    drive: Option<char>,
}

impl Sampler {
    pub(super) fn start(drive: Option<char>, bus: Option<String>) -> Option<Self> {
        let (requests, input) = sync_channel(1);
        let (output, replies) = sync_channel(1);
        std::thread::Builder::new()
            .name("host-readings".into())
            .spawn(move || {
                if let Err(error) = collect(drive, bus, input, output) {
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

    pub(super) fn read(&mut self, models: bool) -> Value {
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
        let Some((when, [cpu, gpu, rx, tx, read, write, short], names)) = &self.last_sample else {
            return Value::Null;
        };
        if when.elapsed() >= EXPIRE {
            return Value::Null;
        }
        let mut host = json!({
            "cpu": cpu.filter(|v| *v <= 100), "gpu": gpu.filter(|v| *v <= 100),
            "rx": rx, "tx": tx, "read": read, "write": write,
            "short": *short == Some(1), "drive": self.drive,
        });
        if models {
            for (key, name) in ["cpuModel", "gpuModel"].into_iter().zip(names) {
                if let Some(name) = name {
                    host[key] = Value::String(name.clone());
                }
            }
        }
        host
    }
}

fn collect(
    drive: Option<char>,
    bus: Option<String>,
    input: Receiver<Instant>,
    output: SyncSender<Sample>,
) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    let exe = std::env::current_exe()?.with_file_name("qwenstein-host.exe");
    let mut child = Command::new(exe)
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .arg(drive.unwrap_or('-').to_string())
        .arg("--live")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let result = sample_stream(
        bus.as_deref(),
        child.stdin.take().unwrap(),
        BufReader::new(child.stdout.take().unwrap()),
        input,
        output,
    );
    let _ = child.kill();
    let _ = child.wait();
    result
}

fn sample_stream(
    bus: Option<&str>,
    mut pipe: impl Write,
    reader: impl BufRead,
    input: Receiver<Instant>,
    output: SyncSender<Sample>,
) -> io::Result<()> {
    // Send the PCI address once over the private pipe. An empty line disables GPU sampling.
    writeln!(pipe, "{}", bus.unwrap_or_default())?;
    let mut lines = reader.lines();
    let mut next = || lines.next().ok_or(io::ErrorKind::UnexpectedEof)?;
    if next()? != "QW-LIVE-1" {
        return Err(io::Error::other("incompatible host helper"));
    }
    // Some CPU brand strings append "w/ Radeon ...". Keep the processor name only.
    let cpu = next()?;
    let names = [
        model_name(cpu.split(" w/ ").next().unwrap()),
        model_name(&next()?),
    ];
    for when in input {
        if when.elapsed() >= INTERVAL {
            continue;
        }
        pipe.write_all(b".")?;
        let values = serde_json::from_str(&next()?)?;
        let _ = output.try_send((when, values, names.clone()));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn selected_device_is_sent_once_and_stays_out_of_snapshots() {
    let (tx, input) = sync_channel(2);
    let (output, rx) = sync_channel(2);
    for _ in 0..2 {
        tx.send(Instant::now()).unwrap();
    }
    drop(tx);
    let mut pipe = Vec::new();
    let helper = b"QW-LIVE-1\r\nAMD Ryzen 7 7840HS w/ Radeon 780M Graphics\r\nSecond GPU\r\n[1,9,2,3,4,5,0]\r\n[2,8,3,4,5,6,0]\r\n";
    sample_stream(Some("0000:82:00.0"), &mut pipe, &helper[..], input, output).unwrap();
    assert_eq!(pipe, b"0000:82:00.0\n..");
    for busy in [9, 8] {
        let (_, counters, names) = rx.try_recv().unwrap();
        assert_eq!(counters[1], Some(busy));
        assert_eq!(names[0].as_deref(), Some("AMD Ryzen 7 7840HS"));
        assert_eq!(names[1].as_deref(), Some("Second GPU"));
    }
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
    assert!(sampler.read(true).is_null());
    let requested = work.try_recv().unwrap();
    let counters = [Some(101), Some(0), Some(12), None, None, Some(7), Some(1)];
    let names = [
        model_name("  CPU (R) @ 3.5GHz "),
        model_name("Selected GPU"),
    ];
    results.send((requested, counters, names.clone())).unwrap();
    let legacy = sampler.read(false);
    assert!(legacy.get("gpuModel").is_none() && legacy.get("cpuModel").is_none());
    let sample = sampler.read(true);
    assert_eq!(sample["gpuModel"], "Selected GPU");
    assert_eq!(sample["cpuModel"], "CPU (R) @ 3.5GHz");
    assert!(work.try_recv().is_err());
    assert!(sample["cpu"].is_null());
    assert_eq!(sample["gpu"], 0);
    assert_eq!(sample["drive"], "D");
    assert_eq!(sample["short"], true);
    assert_eq!(sample["write"], 7);
    sampler.last_sample = Some((Instant::now() - EXPIRE, counters, names));
    assert!(sampler.read(true).is_null());
    assert!(model_name("D:/path").is_none());
    assert!(model_name("   ").is_none());
}
