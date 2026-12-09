## Why
Epic E13 (multithreading done properly). The engine used one thread count for every phase and every idle worker
spun during a generation: prefill wants every core, decode in an oversubscribed VM does better with fewer, and while
the GPU engine runs a turn the CPU workers have nothing to do. Small Rust-side scans (the memory index's BM25) could
not use the worker pool at all, and the OS did not know which CPUs share a core.

## What Changes
- T170: `/sys/module/ringzero/parameters/{prefill,decode,gpu}_threads` set the thread count of the batched
  prefill, of the per-token forward and of a GPU turn (`gpu_threads` in GPU=1 builds only); 0 means the `cores`
  setting. Workers outside the count sleep in hlt with no per-job wake IPI. Raising the count first resyncs each
  added worker to the current job generation (it acknowledges before the next job). Defaults: prefill 0 (the old behaviour),
  decode 0 on bare metal and 3/4 of the CPUs under a hypervisor (measured), gpu 1 (the workers sleep during a GPU turn).
- T171: job kind 3 of the worker pool calls a function on chunks [lo, hi) of a range (`smp::run`); the memory
  index's BM25 passes run on it. A boot self-test checks every index is written once at every thread count.
- T172: each CPU reads its own topology (CPUID leaf 0x1F, else 0xB, hybrid core type from 0x1A);
  `/sys/devices/system/cpu/cpuN/topology/{physical_package_id,core_id,thread_siblings_list,core_cpus_list}`,
  `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus` on hybrid CPUs, and physical id, core id and apicid
  lines in /proc/cpuinfo. Chunk placement does not use it (no measured gain, docs/research/MT_CORES.md).

## Impact
- engine/smp.asm, kernel/src/{smp,engine,llm,sysfs,fs,sys,shell,procfs,memidx,main}.rs.
- Specs: unix-tree, proc. Docs: INFO.md, docs/MANUAL.md, docs/ARCHITECTURE.md, docs/research/MT_CORES.md.
