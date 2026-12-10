// T190: the wasmtime Config settings the host precompiler (tools/wtc) and the kernel loader (wt.rs) must agree on. A
// .cwasm records these tunables and Module::deserialize refuses one built with different values, so both sides
// include this one file (tools/wtc via #[path]).
/// The linear memory is the kernel's wasm slot (256 MiB by default, RINGZERO_WASM_MIB), which never moves.
pub const RESERVATION: u64 = 256 << 20;

pub fn tune(c: &mut wasmtime::Config) {
    // No virtual memory and no fault handler in the kernel: every bounds check, division and stack check is explicit
    // in the compiled code (no guard pages). The memory is reserved and fixed (the slot, wt.rs SlotMemory), so the
    // compiled code may keep its base in a register instead of reloading it after every call; each access is still
    // checked against the current length. Host A/B (docs/research/WASM_SPEED.md, Stage 1): Lua 1.75x -> 1.36x of the
    // guard-page time.
    c.memory_init_cow(false);
    c.memory_reservation(RESERVATION);
    c.memory_guard_size(0);
    c.memory_reservation_for_growth(0);
    c.memory_may_move(false);
    c.signals_based_traps(false);
    // Ctrl-C and the time budget: a deadline check at loop headers and function entries, the epoch advanced by a
    // 10 ms timer tick (wt.rs)
    c.epoch_interruption(true);
}
