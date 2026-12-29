mod adapt;
#[cfg_attr(feature = "ci-stubs", path = "arena_ci.rs")]
mod arena;
#[cfg(all(windows, not(feature = "ci-stubs")))]
pub use arena::{download_model, verify_model};
#[path = "../dev/bench.rs"]
pub mod bench;
#[cfg(all(test, windows))]
#[path = "tests/c1_replay.rs"]
mod c1_replay;
#[path = "../cpu/cpu_pool.rs"]
mod cpu_pool;
#[path = "../cpu/cpu_rows.rs"]
mod cpu_rows;
mod engine;
mod ffi;
#[path = "../dev/kld.rs"]
pub mod kld;
#[cfg(all(test, windows))]
#[path = "tests/mmvq_tests.rs"]
mod mmvq_tests;
#[path = "../model/placement.rs"]
mod placement;
#[path = "../model/plan.rs"]
mod plan;
#[path = "../dev/soak.rs"]
mod soak;
#[path = "../dev/sol.rs"]
mod sol;
#[path = "../server/telemetry.rs"]
pub(crate) mod telemetry;
#[path = "../dev/trace.rs"]
pub mod trace;
#[path = "../dev/ubench.rs"]
pub mod ubench;
pub use cpu_pool::{configure_cpu_workers, worker_limit};
pub(crate) use engine::AutoVram;
#[cfg(test)]
pub(crate) use engine::generation::TestCudaAllocation;
pub use engine::{Budget, Session};

use std::ffi::CStr;
use std::io;

pub fn print_info() -> io::Result<()> {
    let info = device_info()?;
    let gpu = info["gpu"].as_str().unwrap_or_default();
    let driver = info["driver"].as_str().unwrap_or_default();
    let cuda = info["cuda"].as_str().unwrap_or_default();
    println!(
        "{gpu} sm_{}\n{} MiB free / {} MiB total VRAM\nDriver {driver}, CUDA {cuda}\nPCIe {} x{} (maximum link)\ncanMapHostMemory={}\nCU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR={}",
        info["sm"],
        info["vram_free_mib"],
        info["vram_total_mib"],
        info["pcie_gen"],
        info["pcie_width"],
        info["can_map_host_memory"],
        info["can_use_stream_wait_value_nor"],
    );
    println!("{}", cpu_pool::detect_plan(None)?);
    Ok(())
}

fn device_info() -> io::Result<serde_json::Value> {
    let mut json = [0; 1024];
    // The diagnostics query works before the executor opens a context.
    let status =
        unsafe { ffi::qw_info(std::ptr::null_mut(), json.as_mut_ptr().cast(), json.len()) };
    if status != 0 {
        return Err(io::Error::other(format!("qw_info failed ({status})")));
    }
    let json = CStr::from_bytes_until_nul(&json).map_err(io::Error::other)?;
    Ok(serde_json::from_slice(json.to_bytes())?)
}
