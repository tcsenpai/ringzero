## MODIFIED Requirements

### Requirement: Virtual trees are read-only
Every write, append, truncate, create, mkdir, rm or rename under /proc, /sys (but /sys/power/state and, from the shell or agent, module/ringzero/parameters), /dev (but a write of the data devices and the console), /dev/vda, /etc/os-release or /etc/passwd SHALL fail with `read-only file system` in the shell and the agent tools and with EROFS (69) for a WASI program.
Source: kernel/src/fs.rs ROFS, mount_of, check_rw, write; kernel/src/wasm.rs data_ro, path_open

#### Scenario: Program writes sysfs
- **WHEN** python3 opens /sys/devices/system/cpu/online for writing
- **THEN** the open fails with EROFS and nothing changes

## ADDED Requirements

### Requirement: CPU topology files
The system SHALL serve devices/system/cpu/cpuN/topology/{physical_package_id, core_id, thread_siblings_list, core_cpus_list} in /sys from the topology each CPU reads from CPUID (leaf 0x1F, else 0xB), sibling lists in the Linux cpulist format, and on a hybrid CPU (CPUID leaf 0x1A) devices/cpu_core/cpus (P-cores) and devices/cpu_atom/cpus (E-cores).
Source: kernel/src/sysfs.rs nodes, read, cpulist, hybrid; kernel/src/smp.rs read_topo, topo, core_of, ap_init

#### Scenario: Core siblings
- **WHEN** the CPU has no SMT (a QEMU guest with one thread per core) and the user types `!cat /sys/devices/system/cpu/cpu3/topology/thread_siblings_list`
- **THEN** the shell prints `3`

### Requirement: Per-phase engine thread counts
/sys/module/ringzero/parameters/{prefill,decode,gpu}_threads SHALL set the threads of each batched prefill, each one-token forward and (GPU=1 builds) a GPU turn; 0 means `cores` (defaults 0, 0 or 3/4 of the CPUs in a VM, 1). Excluded workers SHALL sleep in hlt unless `!park off`; results SHALL be bit-identical for every count.
Source: kernel/src/smp.rs phase, apply; kernel/src/engine.rs; kernel/src/llm.rs run, gpu_fwd; kernel/src/sysfs.rs phase_write; engine/smp.asm

#### Scenario: Fewer threads for decode
- **WHEN** the user types `!write /sys/module/ringzero/parameters/decode_threads 4` and `/bench`
- **THEN** the bench line says `cores 4`, `!cores` says `decode 4` and 3 more workers sleep, and the generated tokens are the same as with 8

#### Scenario: Out of range
- **WHEN** the user writes 99 to decode_threads on 8 CPUs
- **THEN** the shell prints `write: invalid argument: more threads than online CPUs (0 = the cores setting)` and the value stays

### Requirement: Function job on the worker pool
The worker pool SHALL run a function over chunks [lo, hi) of a range on every thread in use (job kind 3, `smp::run`), each call writing only its own range's outputs; the memory index's BM25 passes SHALL use it. At boot it SHALL check at every thread count that a 10007-index job writes each index once and log the self-test with PASS.
Source: engine/smp.asm tp_run; kernel/src/smp.rs run, run_selftest; kernel/src/memidx.rs bm25, bm25_tf, bm25_score; kernel/src/main.rs

#### Scenario: Boot log
- **WHEN** the system boots on 8 CPUs
- **THEN** the boot log has the function job self-test line with PASS
