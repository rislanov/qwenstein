//! Aggregate snapshots for the opt-in monitor. The server thread never holds
//! a session, device pointer, request body, or lock during serialization/I/O.
#[cfg(windows)]
#[path = "host_metrics.rs"]
mod host_metrics;

use super::{Budget, plan::BLOCKS};
use serde_json::json;
use std::{
    io,
    net::Ipv4Addr,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tiny_http::{Header, Method, Response, Server};

#[derive(Clone, Copy, Default)]
struct Frame {
    phase: &'static str,
    request: u64,
    prompt: usize,
    prefix: usize,
    done: usize,
    output: usize,
    prefill_s: f64,
    first_token_s: Option<f64>,
    steps: usize,
    decode_s: f64,
    misses: u64,
    rows: [u64; 12],
    recent: Option<[u64; 12]>,
    swaps: usize,
    ram_cache: usize,
    queued: Option<[u16; 3]>,
    promotion: Option<[u16; 3]>,
}

impl Frame {
    fn json(self) -> serde_json::Value {
        let routes = self.steps as f64 * (BLOCKS * 8) as f64;
        let hit = (self.steps > 0 && self.misses as f64 <= routes)
            .then(|| 100.0 * (1.0 - self.misses as f64 / routes));
        json!({
            "version": 1, "phase": self.phase, "request": self.request,
            "prompt": self.prompt, "prefix": self.prefix, "done": self.done,
            "output": self.output, "steps": self.steps, "decode_s": self.decode_s,
            "prefill_s": self.prefill_s, "first_token_s": self.first_token_s,
            "hit": hit, "rows": self.rows, "recent": self.recent.filter(|_| self.steps >= 4),
            "queued": self.queued, "promotion": self.promotion,
            "swaps": self.swaps, "ramCache": self.ram_cache,
        })
    }
}

pub(crate) struct Live {
    current: Frame,
    published: Arc<Mutex<Frame>>,
    started: Instant,
    completed: bool,
}

impl Live {
    pub(crate) fn start(
        port: u16,
        capacity: u32,
        budget: &Budget,
        disk_cache: u64,
        gguf: u64,
        session: &super::Session<'_>,
        _shard: &std::path::Path,
    ) -> io::Result<Self> {
        let server = Server::http((Ipv4Addr::LOCALHOST, port)).map_err(io::Error::other)?;
        let host = format!("127.0.0.1:{port}");
        let current = Frame {
            phase: "idle",
            rows: session.initial_rows,
            ..Frame::default()
        };
        let published = Arc::new(Mutex::new(current));
        let weak = Arc::downgrade(&published);
        #[cfg(windows)]
        let target = (std::env::var_os("QWENSTEIN_LIVE_HARDWARE").as_deref() != Some("0".as_ref()))
            .then(|| (host_metrics::volume(_shard), session.pci_bus_id()));
        let allocation = json!({
            "capacity": capacity, "arena": budget.arena_bytes, "kv": budget.kv_bytes,
            "experts": budget.expert_bytes, "free": budget.vram_free_bytes,
            "gguf": gguf, "diskCache": disk_cache,
        });
        std::thread::Builder::new()
            .name("telemetry".into())
            .spawn(move || {
                #[cfg(windows)]
                let mut sampler = std::cell::OnceCell::new();
                while weak.strong_count() != 0 {
                    let Ok(next) = server.recv_timeout(Duration::from_millis(500)) else {
                        break;
                    };
                    let Some(req) = next else { continue };
                    let local = req
                        .headers()
                        .iter()
                        .any(|header| header.field.equiv("Host") && header.value.as_str() == host);
                    if !local || req.method() != &Method::Get || req.url() != "/telemetry" {
                        let _ = req.respond(Response::empty(404));
                        continue;
                    }
                    let Some(shared) = weak.upgrade() else { break };
                    let frame = *shared.lock().unwrap();
                    drop(shared);
                    let mut body = frame.json();
                    for (key, value) in allocation.as_object().unwrap() {
                        body[key] = value.clone();
                    }
                    #[cfg(windows)]
                    {
                        sampler.get_or_init(|| {
                            let (drive, bus) = target.as_ref()?;
                            host_metrics::Sampler::start(*drive, bus.clone())
                        });
                        if let Some(Some(source)) = sampler.get_mut() {
                            // Older v1 dashboards reject unknown fields.
                            let models = req.headers().iter().any(|header| {
                                header.field.equiv("X-Qwenstein-Models")
                                    && header.value.as_str() == "1"
                            });
                            body["host"] = source.read(models);
                        }
                    }
                    let _ = req.respond(
                        Response::from_string(body.to_string())
                            .with_header(
                                Header::from_bytes("Content-Type", "application/json").unwrap(),
                            )
                            .with_header(Header::from_bytes("Cache-Control", "no-store").unwrap()),
                    );
                }
            })?;
        eprintln!("qwenstein telemetry http://127.0.0.1:{port}/telemetry");
        Ok(Self {
            current,
            published,
            started: Instant::now(),
            completed: false,
        })
    }

    // Intermediate frames are lossy. At request boundaries the reader can
    // hold this lock only for a fixed-size copy.
    fn update(&self) {
        if let Ok(mut slot) = self.published.try_lock() {
            *slot = self.current;
        }
    }

    pub(crate) fn begin(&mut self, prefix: usize, prompt: usize) {
        self.started = Instant::now();
        self.completed = false;
        self.current = Frame {
            phase: "prefill",
            request: self.current.request + 1,
            prefix,
            prompt,
            rows: self.current.rows,
            swaps: self.current.swaps,
            ram_cache: self.current.ram_cache,
            ..Frame::default()
        };
        self.update();
    }

    pub(crate) fn progress(&mut self, done: usize) {
        self.current.done = done;
        self.current.prefill_s = self.started.elapsed().as_secs_f64();
        self.update();
    }

    pub(crate) fn first(&mut self, elapsed: Duration, prefill: Duration) {
        self.started = Instant::now();
        self.current.phase = "decode";
        self.current.first_token_s = Some(elapsed.as_secs_f64());
        self.current.prefill_s = prefill.as_secs_f64();
        self.current.done = self.current.prompt;
        self.current.output = 1;
        self.current.recent = None;
        self.update();
    }

    pub(crate) fn step(&mut self, misses: u32) {
        self.current.steps += 1;
        self.current.misses += u64::from(misses);
        self.current.output += 1;
        self.current.decode_s = self.started.elapsed().as_secs_f64();
        self.update();
    }

    pub(super) fn placement(
        &mut self,
        rows: [u64; 12],
        swaps: usize,
        recent: Option<[u64; 12]>,
        ram: Option<usize>,
        adaptive: Option<&super::adapt::Adaptive>,
    ) {
        // A queued copy is not a publication. Keep the last observed promotion
        // across journal checkpoints, but never across a rewind or new request.
        self.current.queued = adaptive.and_then(|a| a.migration(true));
        if swaps != self.current.swaps {
            self.current.promotion = adaptive
                .filter(|_| swaps > self.current.swaps)
                .and_then(|a| a.migration(false));
        }
        self.current.rows = rows;
        self.current.swaps = swaps;
        self.current.recent = recent;
        if let Some(bytes) = ram {
            self.current.ram_cache = bytes;
        }
    }

    pub(crate) fn result(&mut self, completed: bool, generated: usize) {
        self.completed = completed;
        self.current.output = generated;
    }

    pub(crate) fn finish(&mut self, success: bool) {
        if matches!(self.current.phase, "prefill" | "decode") {
            self.current.phase = if success && self.completed {
                "complete"
            } else {
                "failed"
            };
            self.current.queued = None;
            if self.current.phase == "failed" {
                self.current.promotion = None;
            }
            *self.published.lock().unwrap() = self.current;
        }
    }
}

#[cfg(test)]
#[test]
fn telemetry_tracks_observed_work_and_resets_failed_turns() {
    let mut live = Live {
        current: Frame::default(),
        published: Arc::new(Mutex::new(Frame::default())),
        started: Instant::now(),
        completed: false,
    };
    live.begin(512, 256);
    live.progress(128);
    let snapshot = || *live.published.lock().unwrap();
    assert_eq!(snapshot().done, 128);
    assert!(snapshot().json()["hit"].is_null());
    live.first(Duration::from_millis(550), Duration::from_millis(500));
    live.placement([1 << 47; 12], 8, Some([2; 12]), Some(100), None);
    for _ in 0..4 {
        live.step(40);
    }
    live.current.promotion = Some([12, 47, 5]);
    live.current.queued = Some([13, 32, 1]);
    live.result(true, 5);
    live.finish(true);
    let completed = live.published.lock().unwrap().json();
    assert_eq!(completed["phase"], "complete");
    assert_eq!(completed["hit"].as_f64(), Some(87.5));
    assert_eq!(completed["recent"][0], 2);
    assert_eq!(completed["rows"][0], 1u64 << 47);
    assert_eq!(completed["output"], 5);
    assert_eq!(completed["promotion"], json!([12, 47, 5]));
    assert!(completed["queued"].is_null());
    live.begin(0, 128);
    assert!(live.current.promotion.is_none());
    live.current.promotion = Some([14, 3, 6]);
    live.placement([0; 12], 0, None, None, None);
    assert!(live.current.promotion.is_none());
    live.current.promotion = Some([15, 9, 10]);
    live.finish(false);
    let failed = live.published.lock().unwrap().json();
    assert_eq!(failed["phase"], "failed");
    assert_eq!(failed["request"], 2);
    assert_eq!(failed["steps"], 0);
    assert!(failed["recent"].is_null());
    assert!(failed["promotion"].is_null());
    assert!(failed["first_token_s"].is_null());
}
