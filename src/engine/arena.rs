//! Original routed weights interleaved by expert in an immutable Windows host arena.

#![cfg(windows)]

use super::{
    ffi,
    plan::{BLOCKS, EXPERTS, Plan},
};
use crate::gguf::MappedWeights;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    os::windows::fs::FileExt,
    path::{Path, PathBuf},
    ptr, thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[path = "arena_windows.rs"]
mod windows;
use windows::{Region, direct_read_handle, file_identity};

const ALIGN: usize = 4096;
pub(super) const REGISTER_CHUNK: usize = 1 << 30;
const READ_CHUNK: usize = 16 << 20;
const READERS: usize = 4;
const PLANES: [&str; 3] = ["gate", "up", "down"];

#[derive(Clone, Copy, Default)]
struct Layer {
    start: usize,
    sizes: [usize; 3],
    stride: usize,
}

impl Layer {
    fn offset(self, expert: usize, plane: usize) -> usize {
        self.start + expert * self.stride + self.sizes[..plane].iter().sum::<usize>()
    }
}

#[derive(Clone, Copy)]
struct Source {
    shard: usize,
    at: u64,
    layer: Layer,
    plane: usize,
}

pub(super) struct ExpertArena {
    region: Region,
    layers: [Layer; BLOCKS],
    bytes: usize,
    registered: usize,
    verification_hit: bool,
    verify_s: f64,
    read_s: f64,
    register_s: f64,
}

impl ExpertArena {
    pub(super) fn read(weights: &MappedWeights<'_>, plan: &Plan<'_>) -> io::Result<Self> {
        let start = Instant::now();
        let files = weights.files();
        let verification_hit = verify(weights, files)?;
        let verify_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut bytes = 0;
        let mut layers = [Layer::default(); BLOCKS];
        let mut sources = Vec::with_capacity(BLOCKS * 3);
        for (index, layer) in layers.iter_mut().enumerate() {
            let sizes = plan.experts[index].map(|plane| plane.len() / EXPERTS);
            let stride = sizes.iter().sum::<usize>().next_multiple_of(ALIGN);
            *layer = Layer {
                start: bytes,
                sizes,
                stride,
            };
            bytes += stride * EXPERTS;
            for (plane, label) in PLANES.iter().enumerate() {
                let (shard, at, length) = weights
                    .tensor_location(&format!("blk.{index}.ffn_{label}_exps.weight"))
                    .filter(|&(_, _, length)| length as usize == sizes[plane] * EXPERTS)
                    .ok_or_else(|| io::Error::other("missing or invalid expert plane location"))?;
                debug_assert_eq!(length as usize, plan.experts[index][plane].len());
                sources.push(Source {
                    shard,
                    at,
                    layer: *layer,
                    plane,
                });
            }
        }
        sources.sort_unstable_by_key(|source| (source.shard, source.at));
        let region = Region::plain(bytes)?;
        thread::scope(|scope| {
            let mut readers = Vec::with_capacity(READERS);
            for worker in 0..READERS {
                let region = &region;
                let sources = &sources;
                readers.push(
                    thread::Builder::new()
                        .name(format!("qw-weight-read-{worker}"))
                        .spawn_scoped(scope, move || {
                            read_workers(files, sources, worker, region)
                        })?,
                );
            }
            for reader in readers {
                reader
                    .join()
                    .map_err(|_| io::Error::other("expert arena reader panicked"))??;
            }
            Ok::<_, io::Error>(())
        })?;
        Ok(Self {
            region,
            layers,
            bytes,
            registered: 0,
            verification_hit,
            verify_s,
            read_s: start.elapsed().as_secs_f64(),
            register_s: 0.0,
        })
    }

    pub(super) fn register(&mut self) -> io::Result<()> {
        let start = Instant::now();
        while self.registered < self.bytes {
            let tail = (self.bytes - self.registered).min(REGISTER_CHUNK);
            let host = unsafe { self.region.as_ptr().add(self.registered) };
            let code = unsafe { ffi::qw_register_expert_memory(host.cast(), tail) };
            if code != 0 {
                return Err(io::Error::other(format!(
                    "register expert arena at {} bytes: CUDA status {code}",
                    self.registered
                )));
            }
            self.registered += tail;
        }
        self.register_s = start.elapsed().as_secs_f64();
        Ok(())
    }

    pub(super) fn planes(&self, layer: usize, expert: usize) -> [&[u8]; 3] {
        assert!(expert < EXPERTS);
        let layer = self.layers[layer];
        std::array::from_fn(|plane| unsafe {
            std::slice::from_raw_parts(
                self.region.as_ptr().add(layer.offset(expert, plane)),
                layer.sizes[plane],
            )
        })
    }

    pub(super) fn all_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.region.as_ptr(), self.bytes) }
    }

    pub(super) fn timings(&self) -> Value {
        json!({
            "arena_bytes": self.bytes, "large_pages": false,
            "verification_hit": self.verification_hit, "verify_s": self.verify_s,
            "read_s": self.read_s, "register_s": self.register_s,
            "total_s": self.verify_s + self.read_s + self.register_s,
        })
    }
}

impl Drop for ExpertArena {
    fn drop(&mut self) {
        let mut failed = false;
        for start in (0..self.registered).step_by(REGISTER_CHUNK) {
            let status =
                unsafe { ffi::qw_unregister_expert_memory(self.region.as_ptr().add(start).cast()) };
            failed |= status != 0;
        }
        if failed {
            eprintln!("CUDA could not release registered expert memory");
            self.region.leak();
        }
    }
}

fn read_workers(
    files: [&File; 2],
    sources: &[Source],
    worker: usize,
    destination: &Region,
) -> io::Result<()> {
    let handles = [direct_read_handle(files[0])?, direct_read_handle(files[1])?];
    let region = Region::plain(READ_CHUNK + 2 * ALIGN)?;
    let buffer = unsafe { std::slice::from_raw_parts_mut(region.as_ptr(), READ_CHUNK + 2 * ALIGN) };
    for source in sources.iter().skip(worker).step_by(READERS) {
        let width = source.layer.sizes[source.plane];
        let batch = READ_CHUNK / width;
        for expert in (0..EXPERTS).step_by(batch) {
            let count = batch.min(EXPERTS - expert);
            let offset = source.at + (expert * width) as u64;
            let aligned = offset & !(ALIGN as u64 - 1);
            let skip = (offset - aligned) as usize;
            let needed = skip + count * width;
            let request = needed.next_multiple_of(ALIGN);
            if handles[source.shard].seek_read(&mut buffer[..request], aligned)? < needed {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short unbuffered expert read",
                ));
            }
            for index in 0..count {
                let output = source.layer.offset(expert + index, source.plane);
                // Each job owns a distinct layer plane. Batches never overlap.
                unsafe {
                    ptr::copy_nonoverlapping(
                        buffer.as_ptr().add(skip + index * width),
                        destination.as_ptr().add(output),
                        width,
                    );
                }
            }
        }
    }
    Ok(())
}

fn verify(weights: &MappedWeights<'_>, files: [&File; 2]) -> io::Result<bool> {
    let path = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other("LOCALAPPDATA is missing"))?
        .join("qwenstein")
        .join("verified.json");
    let receipt = json!({
        "shards": [file_identity(files[0])?, file_identity(files[1])?],
        "pinned_sha256": weights.weight_hashes(),
    });
    if fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .as_ref()
        == Some(&receipt)
    {
        return Ok(true);
    }
    weights.verify_pinned_weights(|index| direct_sha256(files[index]))?;
    if let Err(error) = write_receipt(&path, &receipt) {
        eprintln!("could not cache verified GGUF identity: {error}");
    }
    Ok(false)
}

fn direct_sha256(file: &File) -> io::Result<String> {
    const HASH_CHUNK: usize = 4 << 20;
    let len = file.metadata()?.len();
    let handle = direct_read_handle(file)?;
    let region = Region::plain(HASH_CHUNK)?;
    let buffer = unsafe { std::slice::from_raw_parts_mut(region.as_ptr(), HASH_CHUNK) };
    let mut hash = Sha256::new();
    let mut offset = 0;
    while offset < len {
        let payload = (len - offset).min(HASH_CHUNK as u64) as usize;
        let request = payload.next_multiple_of(ALIGN);
        if handle.seek_read(&mut buffer[..request], offset)? < payload {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short unbuffered SHA-256 read",
            ));
        }
        hash.update(&buffer[..payload]);
        offset += payload as u64;
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn write_receipt(path: &Path, receipt: &Value) -> io::Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(io::Error::other)?
        .as_nanos();
    let draft = path.with_file_name(format!("verified-{}-{nanos}.tmp", std::process::id()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&draft)?;
        serde_json::to_writer(&mut file, receipt)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        drop(file);
        fs::rename(&draft, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(draft);
    }
    result
}
