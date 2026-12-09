// T190 spike: the wasmtime Config settings the host precompiler (tools/wtc) and the kernel loader (wt.rs) must
// agree on. A .cwasm records these tunables and Module::deserialize refuses one built with different values, so
// both sides include this one file (tools/wtc via #[path]).
pub fn tune(c: &mut wasmtime::Config) {
    // no virtual memory and no fault handler in the kernel: linear memories are plain heap allocations, every
    // bounds check, division and stack check is explicit in the compiled code
    c.memory_init_cow(false);
    c.memory_reservation(0);
    c.memory_guard_size(0);
    c.memory_reservation_for_growth(0);
    c.signals_based_traps(false);
    // Ctrl-C and the time budget: a deadline check at loop headers and function entries (the tick that advances
    // the epoch is not wired in the spike, so the deadline never passes; the check's cost is measured)
    c.epoch_interruption(true);
}
