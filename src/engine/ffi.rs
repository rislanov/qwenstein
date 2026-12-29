use super::{
    engine::{
        Config,
        generation::{TokenInput, TokenOutput},
    },
    plan::Tensor,
};
use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
pub(super) struct ExpertSwap {
    pub layer: c_int,
    pub expert: c_int,
    pub victim: c_int,
    pub new_slot: c_int,
    pub old_slot: c_int,
    pub gate: *const c_void,
    pub up: *const c_void,
    pub down: *const c_void,
}
const _: () = assert!(std::mem::size_of::<ExpertSwap>() == 48);

unsafe extern "C" {
    pub(super) fn qw_baseline_fitted_residency(
        ctx: *mut c_void,
        reference: *const i32,
        slots: *const u32,
        expert_budget: u64,
    ) -> c_int;
    pub(super) fn qw_baseline_mapped_count(ctx: *mut c_void, count: *mut u64) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_baseline_split_probe(ctx: *mut c_void) -> c_int;
    pub(super) fn qw_adapt_open(ctx: *mut c_void) -> c_int;
    pub(super) fn qw_adapt_counts(ctx: *mut c_void, counts: *mut *const u32) -> c_int;
    pub(super) fn qw_adapt_set_counts(ctx: *mut c_void, counts: *const u32) -> c_int;
    pub(super) fn qw_adapt_swap(
        ctx: *mut c_void,
        swaps: *mut ExpertSwap,
        count: c_int,
        boundary: u32,
    ) -> c_int;
    pub(super) fn qw_adapt_advance(ctx: *mut c_void, prefill: c_int) -> c_int;
    pub(super) fn qw_adapt_cancel(ctx: *mut c_void) -> c_int;
    pub(super) fn qw_adapt_reset(ctx: *mut c_void) -> c_int;
    #[cfg(windows)]
    pub(super) fn qw_register_expert_memory(host: *mut c_void, bytes: usize) -> i32;
    #[cfg(windows)]
    pub(super) fn qw_unregister_expert_memory(host: *mut c_void) -> i32;
    pub(super) fn qw_expert_source(
        ctx: *mut c_void,
        host: *const c_void,
        bytes: usize,
        chunk: usize,
    ) -> i32;
    #[cfg(windows)]
    pub(super) fn qw_device_pci_bus_id(ctx: *const c_void, id: *mut c_char, cap: c_int) -> c_int;
    #[cfg(all(test, windows))]
    pub(super) fn qw_test_history_open(save: i32, ctx: *mut *mut c_void) -> c_int;
    #[cfg(all(test, windows))]
    pub(super) fn qw_test_history_verify(ctx: *mut c_void) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_test_expanded_pool_v1(verified: *mut u64) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_test_qsa_512k(
        batch: i32,
        scores: *mut f32,
        rows: *mut i32,
        attention: *mut f32,
    ) -> c_int;
    pub(super) fn qw_device_memory(compact: *mut u32, total_bytes: *mut u64) -> c_int;
    pub(super) fn qw_info(ctx: *mut c_void, json: *mut c_char, cap: usize) -> c_int;
    pub(super) fn qw_open(config: *const Config, out: *mut *mut c_void) -> c_int;
    pub(super) fn qw_open_budgeted(
        config: *const Config,
        expert_bytes: u64,
        out: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn qw_open_expanded_v1(
        config: *const Config,
        ceiling: u64,
        actual: *mut u64,
        selected: *mut u64,
        out: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn qw_open_fixed_geometry(
        config: *const Config,
        primary: u64,
        actual: *mut u64,
        selected: *mut u64,
        out: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn qw_close(ctx: *mut c_void);
    pub(super) fn qw_load_dense(ctx: *mut c_void, tensors: *const Tensor, count: c_int) -> c_int;
    pub(super) fn qw_slots_configure(ctx: *mut c_void, slots_per_pool: *const i32) -> c_int;
    pub(super) fn qw_slot_fill(
        ctx: *mut c_void,
        layer: c_int,
        expert: c_int,
        slot: c_int,
        gate: *const c_void,
        up: *const c_void,
        down: *const c_void,
    ) -> c_int;
    pub(super) fn qw_slot_table_publish(ctx: *mut c_void) -> c_int;
    pub(super) fn qw_alloc_doorbells(out: *mut *mut c_void, bytes: *mut usize) -> c_int;
    pub(super) fn qw_free_doorbells(host: *mut c_void);
    pub(super) fn qw_set_doorbells(ctx: *mut c_void, host: *mut c_void, bytes: usize) -> c_int;
    pub(super) fn qw_alloc_prefill_job(out: *mut *mut c_void, bytes: *mut usize) -> c_int;
    pub(super) fn qw_set_prefill_job(ctx: *mut c_void, host: *mut c_void, bytes: usize) -> c_int;
    pub(super) fn qw_prefill_uses_jobs(ctx: *mut c_void, rows: c_int) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_prefill_mixed_probe(ctx: *mut c_void, out: *mut f32, rows: c_int) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_test_prefill_allocation_failure(ctx: *mut c_void) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_test_runtime_allocation_failure(ctx: *mut c_void, point: c_int) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_prefill_job_probe(
        ctx: *mut c_void,
        counts: *const i32,
        experts: c_int,
        mixed: *const f32,
        down: *mut f32,
    ) -> c_int;
    pub(super) fn qw_cpu_topology(
        group: *mut u16,
        allowed: *mut u64,
        core: *mut u8,
        efficiency: *mut u8,
    ) -> c_int;
    pub(super) fn qw_pin_cpu(group: u16, id: u8, previous: *mut usize) -> c_int;
    pub(super) fn qw_restore_host(previous: usize);
    pub(super) fn qw_doorbell_probe(ctx: *mut c_void, rounds: c_int, readings: *mut u64) -> c_int;
    pub(super) fn qw_token_io(
        ctx: *mut c_void,
        input: *mut *mut TokenInput,
        output: *mut *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_set_eager(ctx: *mut c_void, eager: c_int) -> c_int;
    pub(super) fn qw_set_route_capture(
        ctx: *mut c_void,
        enable: c_int,
        receipt: *mut *const u8,
    ) -> c_int;
    pub(super) fn qw_profile_enable(ctx: *mut c_void, enable: c_int) -> c_int;
    pub(super) fn qw_profile_read(
        ctx: *mut c_void,
        phases: *mut f64,
        count: c_int,
        tokens: *mut c_int,
    ) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_profiler(start: c_int) -> c_int;
    pub(super) fn qw_decode(
        ctx: *mut c_void,
        input: *mut TokenInput,
        output: *mut TokenOutput,
        logits: *mut f32,
    ) -> c_int;
    pub(super) fn qw_ingest(
        ctx: *mut c_void,
        input: *mut TokenInput,
        output: *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_window(
        ctx: *mut c_void,
        input: *const TokenInput,
        count: c_int,
        ids: *mut u32,
        output: *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_window_logits(
        ctx: *mut c_void,
        input: *const TokenInput,
        count: c_int,
        ids: *mut u32,
        output: *mut TokenOutput,
        logits: *mut f32,
    ) -> c_int;
    pub(super) fn qw_window_prefill(
        ctx: *mut c_void,
        input: *const TokenInput,
        count: c_int,
        head: c_int,
        output: *mut TokenOutput,
        logits: *mut f32,
    ) -> c_int;
    pub(super) fn qw_window_begin(
        ctx: *mut c_void,
        input: *const TokenInput,
        count: c_int,
        ids: *mut u32,
        output: *mut TokenOutput,
        logits: *mut f32,
    ) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_window_accept(
        ctx: *mut c_void,
        accepted: c_int,
        output: *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_warm_mode(ctx: *mut c_void, mode: c_int);
    #[cfg(test)]
    pub(super) fn qw_slot_witness(
        ctx: *mut c_void,
        table: *mut i32,
        entries: usize,
        state: *mut u32,
    ) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_abort_warm_once(ctx: *mut c_void, stage: c_int) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_restored_weights(ctx: *mut c_void, slots: *mut i32) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_prefill(
        ctx: *mut c_void,
        rows: *const TokenInput,
        count: c_int,
        all_logits: c_int,
        on_logits: unsafe extern "C" fn(*mut c_void, *const f32, c_int, c_int) -> c_int,
        user: *mut c_void,
        output: *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_prefill_with_nt(
        ctx: *mut c_void,
        rows: *const TokenInput,
        count: c_int,
        all_logits: c_int,
        nt_override: c_int,
        on_logits: unsafe extern "C" fn(*mut c_void, *const f32, c_int, c_int) -> c_int,
        user: *mut c_void,
        output: *mut TokenOutput,
    ) -> c_int;
    pub(super) fn qw_checkpoint(ctx: *mut c_void, op: c_int, slot: c_int, position: u32) -> c_int;
    pub(super) fn qw_stats(ctx: *mut c_void, out: *mut c_void, bytes: usize) -> c_int;
    pub(super) fn qw_synthetic_depth(ctx: *mut c_void, position: u32) -> c_int;
    #[cfg(test)]
    pub(super) fn qw_op(
        ctx: *mut c_void,
        op: c_int,
        site: c_int,
        input: *const c_void,
        output: *mut c_void,
    ) -> c_int;
}
