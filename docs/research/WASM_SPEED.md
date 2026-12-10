# T188: making WASI and C programs faster on ringzero

Research only: no kernel change, no boot. Every number below is either measured on ringzero earlier (cited to the
repo doc that has it) or read from a primary source listed in [Sources](#sources) (all accessed 2026-12-09).
Anything not backed by one of those is marked **estimate** or **unmeasured**.

## Where we are

Programs run in ring 0 under wasmi 2.0.3 (an interpreter), with fuel slices for the time budget and Ctrl-C
(`kernel/src/wasm.rs`), crate features `stable, validate, portable-dispatch, libm, simd`, default compilation mode
(lazy translation, eager validation), `fuel_per_bytes_translated = 0`. Measured (docs/research/XCC.md, 8 vCPU KVM
guest vs wasmtime on the same box):

| Work | ringzero (wasmi) | host wasmtime | ratio |
|---|---:|---:|---:|
| cc hello.c | 590-660 ms | 10 ms | ~60x |
| cc tests/valtest.c (2,596 lines) | 8.7 s | 122 ms | ~71x |
| Lua 5.4.8, 34 compiles + link | 840 s | ~8 s | ~100x |

Two facts from the same doc frame everything below:

- **Most of a cc run is the preprocessor**: lvm.c takes 1.59 s under wasmtime, 1.26 s of it preprocessing; native wcc
  takes 33 ms for the whole file. A wasm build under a JIT is normally within a small factor of native, so a 38x gap
  under wasmtime points at the program, not the runtime.
- **ringzero's wasmi is slower than wasmi should be.** In wasmi's own benchmark suite (below) wasmi v2 is 6-16x
  slower than Wasmtime's Cranelift backend on the same machine; on ringzero the gap to host wasmtime is 60-100x. A
  factor of roughly 5-10x is therefore in ringzero's configuration or environment, not in interpretation itself.
  XCC.md also notes run times varying up to 3x for the same fuel.

### Reference benchmarks (wasmi-benchmarks repo, AMD EPYC 7763)

CoreMark score (higher is better; data commit d756ec6554, 2026-08-10):

| Runtime | EPYC 7763 | Xeon 8370C |
|---|---:|---:|
| wasmi v2 (eager, checked) | 1,839 | 3,103 |
| wasmtime Pulley (interpreter) | 1,140 | 1,337 |
| wasm3 | 1,121 | 2,051 |
| wasmtime Winch (baseline JIT) | 11,806 | 9,112 |
| wasmtime Cranelift (optimizing) | 23,011 | 19,366 |

Execute and startup (compile) times in ms (criterion, data commit 98aa57bb38, 2026-08-27; wasmi 2.0.0-beta.10 with
`auto-dispatch` and no fuel, wasmtime 47 with `default-features = false`, so single-threaded compilation):

| Execute | wasmi v2 | Pulley | Winch | Cranelift | Cranelift speedup over wasmi |
|---|---:|---:|---:|---:|---:|
| json-parse | 73.0 | 171 | 11.2 | 5.76 | 12.7x |
| sort | 431 | 818 | 96.3 | 40.6 | 10.6x |
| compression | 76.8 | 154 | 13.8 | 9.94 | 7.7x |
| fibonacci-rec | 41.1 | 54.4 | 6.89 | 6.63 | 6.2x |
| matrix-mul | 912 | 2,230 | 106 | 57.5 | 15.9x |
| nbody | 153 | 678 | 48.5 | 11.1 | 13.8x |

| Startup (module size) | wasmi eager | wasmi lazy-translation | wasmi lazy | Pulley | Winch | Cranelift |
|---|---:|---:|---:|---:|---:|---:|
| bz2 (150 KB) | 2.31 | 0.618 | 0.088 | 106 | 9.65 | 91.8 |
| spidermonkey (4.2 MB) | 118 | 30.5 | 1.68 | 5,230 | 757 | 4,710 |
| ffmpeg (19.2 MB) | 441 | 114 | 10.1 | 19,100 | 2,720 | 18,000 |

Takeaways: **Pulley is slower than wasmi v2** (about 2x on execution, and it pays a Cranelift compile), so it is
not a speed option for ringzero. Native Cranelift code is 6-16x faster than wasmi v2; Winch is 4-9x faster at
about 1/6 of Cranelift's compile time.

## Option 0: cheap wins on what exists

### XCC (cc.wasm)

- **malloc.** XCC's libc `malloc`/`free` is the K&R allocator (`libsrc/stdlib/malloc.c` at the pinned commit: "Memory
  allocator by Kernighan and Ritchie"; `free` walks the free list). Lua spent 99.6% of its time in that `free` and a
  size-class allocator took locals.lua from 63 s to 0.13 s (XCC.md, T185). cc.wasm links the same libc. Its
  preprocessor reads every line with `getline`, which grows its buffer with `realloc` per line and goes through
  `fgetc` -> `fread` -> the FILE's read hook one byte at a time (`libsrc/stdio/getline.c`, `fgetc.c`, `fread.c`).
  **Hypothesis, unmeasured**: the allocator explains most of the 38x preprocessor gap. If preprocessing fell to near
  native share, a compile would get up to about 4x faster (it is ~79% of lvm.c's time), on the host and on ringzero
  alike. Check first with the same method as Lua (node `--cpu-prof` on cc.wasm compiling lvm.c, host only), then
  link the `tools/lua/rz` allocator into cc.wasm in `tools/xcc.sh`.
- `getline` via per-byte `fgetc` is the second suspect; a buffered `getline` in libc is a small patch if the profile
  shows it.
- Effort: 0.5-1 day. Breaks nothing on the OS side: cc.wasm is rebuilt on the host. Fit: unchanged, `cc` stays `cc`.

### wasmi configuration

| Knob | Today | What to try | Evidence |
|---|---|---|---|
| dispatch | `portable-dispatch` (loop) | tail-call dispatch | wasmi 2.0 makes tail-call dispatch the fast default; on `x86_64-unknown-none` it compiled to real calls with stack arguments and overflowed (docs/M5B_WASI_RESULT.md). wasmi's `unstable` feature uses Rust's `become` to force tail calls on nightly (CHANGELOG 2.0.0). Cause on this target is **unknown** (candidates: the soft-float ABI, `force-frame-pointers`); find it with objdump of a host cross-build. Speed difference **unquantified** upstream. |
| fuel | on, slices | measure the cost | Wasmi meters per basic block of the input wasm (CHANGELOG 2.0.0, "stable fuel"). Fuel is needed for Ctrl-C and the budget; an A/B with fuel off on the bench tells what it costs. **Unmeasured.** |
| compilation mode | `LazyTranslation` (default) | `Lazy` for big modules | Startup table above: spidermonkey 30.5 ms -> 1.68 ms. Matters for python3.wasm (31 MB) and qjs, not for cc. Validation still happens per function on first use, so a bad module traps mid-run instead of failing at load. |
| floats | soft-float kernel target, `libm` | measure float-heavy work | The kernel is `x86_64-unknown-none` (soft-float ABI), so wasmi's f32/f64 operators run as software float in ring 0. Costs float-heavy Lua/sqlite work, not cc. A hard-float target would need FPU state care in Rust ISRs. **Unmeasured.** |
| version | 2.0.3 | 2.0.5 | Bug fixes only (constant expressions, a v128 host-function check, a Debug race); no speed notes. Take it, no expected gain. |
| run-to-run variance | up to 3x for the same fuel | find the cause | fuel per run is deterministic, so ms per M fuel isolates the environment (other cores, timer, console path). |

Effort: 1-3 days for measuring and the safe knobs. Security: unchanged (same interpreter, same validation).

## Option 1: Wasmtime, no_std, modules precompiled on the host (.cwasm)

### What the docs and source say (Wasmtime 51.0.1, released 2026-12-05)

- **no_std is supported for a subset of features**: `runtime`, `gc`, `component-model`, `pulley`, `async`, `debug`,
  `debug-builtins`, `demangle`, `anyhow`. **Not Cranelift or Winch**: "no_std platforms must be used in AOT mode
  where the module is precompiled elsewhere" (stability-platform-support). In the crate's Cargo.toml `cranelift`
  and `winch` both pull in `std`.
- **Native code, not only Pulley, runs in no_std.** The `examples/min-platform` embedding is built in Wasmtime's CI
  for `x86_64-unknown-none` (ringzero's target). Its host precompiles modules for that triple with
  `Config::target`, and for a platform without signals sets `memory_init_cow(false)`, `memory_reservation(0)`,
  `memory_guard_size(0)`, `memory_reservation_for_growth(0)`, `signals_based_traps(false)`; the embedding loads them
  with `Module::deserialize`.
- **What the embedder provides** (`wasmtime-platform.h`): always `wasmtime_tls_get`/`wasmtime_tls_set` (one pointer;
  "storage in static memory is ok if the embedder knows it won't be using threads") and `wasmtime_page_size`.
  Optional: `custom-virtual-memory` (mmap/mprotect/memory images), `custom-native-signals` (a trap handler
  installed with `wasmtime_init_traps`), `custom-sync-primitives`, `custom-fiber`. The header "is not guaranteed to
  be stable"; it changes with Wasmtime.
- **Executable memory without virtual memory**: the embedding passes a `CustomCodeMemory`
  (`Config::with_custom_code_memory`) whose `publish_executable`/`unpublish_executable` flip page permissions. In
  ringzero that is clearing NX (and setting read-only) on the 4 KiB pages of the code image; `mem.rs` already walks
  and splits pages.
- **Floats in a soft-float kernel**: on x86_64 the example calls `config.x86_float_abi_ok(true)` and
  `config.detect_host_feature` with `raw_cpuid` (already a ringzero dependency), and the host enables
  `has_sse3, has_ssse3, has_sse41, has_sse42, has_fma` so compiled code makes no float libcalls. Compiled wasm then
  uses XMM registers in ring 0: ringzero enables SSE/AVX for the engine, and its Rust code is soft-float, so XMM
  state is only touched by the NASM engine and by wasm code. Needs a check that nothing keeps XMM state across a call
  that can run wasm.
- **Ring 0 without MMU guard pages: yes.** With `signals_based_traps(false)` "generated code will be slower because
  bounds must be explicitly checked along with other conditions like division by zero" (config.rs), and Spectre
  heap/table mitigations must be off. Stack overflow is checked explicitly by Wasmtime (`max_wasm_stack`), guard
  pages are only defence in depth (security page). The bounds-check cost is **unmeasured**.
- **Interruption**: Wasmtime fuel traps when it runs out unless used with async yields. The clean fit is epochs:
  `Config::epoch_interruption(true)`, the BSP's existing TSC-deadline timer (vector 0xF1, today EOI-only) calls
  `Engine::increment_epoch`, and `Store::epoch_deadline_callback` checks Ctrl-C and the budget and returns
  `UpdateDeadline::Continue(n)` or `Interrupt`. Wasmtime documents this as coarse-grained, not deterministic. The
  `M fuel` field of the `[wasm]` line goes away for these runs.
- **Linear memory**: without `custom-virtual-memory` memories are heap allocations; `Config::with_host_memory`
  (a `MemoryCreator`, available with `runtime`) can place them in ringzero's wasm slot, so the 192 MiB kernel heap
  is not used for them.
- **WASI**: Wasmtime's WASI crates do not build for custom targets ("WASI support does not work on custom
  targets"). ringzero keeps its own WASI layer and ports it: wasmi "loosely mirrors the Wasmtime API" (wasmi
  README), so `Linker::func_wrap`, `Caller`, `Store` code moves mostly as is; the resumable-call loop is replaced by
  the epoch callback.
- **Version lock**: a .cwasm is an ELF whose engine section holds the Wasmtime version string and a postcard
  `Metadata` with the target triple, Cranelift shared and ISA flags, tunables and wasm feature bits; each is checked
  at load (`engine/serialization.rs`). Any Wasmtime upgrade or `Config` change means recompiling every .cwasm on the
  host with the exact same `Config`. Wasmtime ships a new major release every month (stability-release).
- **Trust**: `Module::deserialize` is `unsafe`: "should not, for example, be exposed to arbitrary user input ...
  could trivially be used to execute arbitrary code". A .cwasm is ring-0 machine code, the same trust as the
  kernel image.
- **Size**: the docs report about 400 KB for the min-platform embedding library on Linux, and 698 KB for a minimal
  C API build with nightly size flags (examples-minimal, numbers from 2024-12). Plus a second wasmparser version
  (Wasmtime 51 uses 0.263, ringzero's lowering uses 0.228). **Estimate: +0.5-1 MB** of kernel.
- **Toolchain**: Wasmtime 51 needs Rust 1.97; ringzero pins 1.92. Either bump the toolchain (the `/prefill` state
  hash must stay equal) or pin an older Wasmtime whose `rust-version` is at most 1.92.
- **Winch is out for ring 0 without signals**: "Disabling this option [signals_based_traps] is not compatible with
  the Winch compiler", and epoch interruption is not compatible with Winch either (config.rs).

### Coexistence with wasmi

Yes, and it is the point: Wasmtime runs only what has a trusted .cwasm; everything else stays on wasmi, including
every module cc.wasm writes on the OS (no compiler in the kernel). `!run NAME` would look up an AOT image for
`/bin/NAME.wasm` and fall back to wasmi when there is none, when its hash does not match, or when its engine
metadata is rejected. Legacy exceptions: Wasmtime's legacy-exceptions switch is a hidden, deprecated spec-test
option, so a module that needs them (XCC's setjmp/longjmp) is lowered on the host with the same `wasm_eh.rs` logic
before precompiling, or simply stays on wasmi.

### Speed, effort, breakage, security, Unix fit

- **Speedup (estimate)**: for shipped /bin apps, cc.wasm included, execution moves from wasmi to Cranelift code:
  6-16x by the benchmarks, more if part of ringzero's extra 5-10x gap is interpreter-specific (dispatch, soft
  floats, fuel). Ceiling: host wasmtime (valtest 122 ms vs 8.7 s today), minus the explicit bounds checks. Startup
  is a deserialize plus relocation, no compile.
- **Effort (estimate)**: 5-8 agent days. Toolchain or version pin 1-2; platform glue (TLS, code memory/NX, features,
  epoch tick, host memory) 1-2; port the WASI layer 2-3; host precompile step in `tools/wasm_apps.sh` plus a
  build-time hash manifest 1; tests 1.
- **What breaks**: the per-run fuel number; the .cwasm set on every Wasmtime bump; modules with legacy exceptions
  unless lowered first; the kernel grows. Must keep: SELFTEST PASS, the state hash, the y/N gate (it lives in the
  WASI host functions, so it ports with them).
- **Security**: the wasm sandbox stays (validation and bounds checks are in the compiled code), but its enforcement
  moves from a Rust interpreter to Cranelift output running in ring 0 with no guard region: a miscompile is a kernel
  compromise. The .cwasm files must be as trusted as the kernel: the kernel embeds their SHA-256 at build time and
  refuses anything else; they live where programs cannot write (`/var/lib/ringzero`, already EACCES for programs),
  never in a user-writable /bin.
- **Unix fit**: invisible to users and to the model: `/bin/NAME.wasm` stays the program, `!run` and `run_wasm` are
  unchanged. The AOT image is a private cache, like an ld.so cache. Optionally say which engine ran in the `[wasm]`
  status line.

## Option 2: native ELF in ring 3 (T32)

### What ringzero needs

| Piece | Today | Needed |
|---|---|---|
| GDT | null, kernel code/data, one TSS per CPU (`idt.rs`) | user code/data segments, TSS `rsp0` per CPU for interrupts from ring 3 |
| syscall entry | none | `STAR`/`LSTAR`/`SFMASK`, an entry stub with `swapgs` and a per-CPU kernel stack, `sysretq` back |
| page tables | one CR3, identity map with 2 MiB pages, shared by all CPUs (`mem.rs`) | a CR3 per process: kernel half shared and supervisor-only, a user half; SMEP/SMAP; user pointers copied and checked |
| faults | any fault is a kernel fault dump | a fault from ring 3 kills the process and returns to the shell |
| budget, Ctrl-C | fuel slices | timer preemption: the TSC-deadline interrupt checks whether it interrupted ring 3 and ends the process |
| loader | none | static ELF (`ET_EXEC` or static-PIE), initial stack with argc, argv, envp, auxv (`AT_PHDR`, `AT_PAGESZ`, `AT_RANDOM` for musl) |
| lifecycle | one wasm run at a time | create, run, exit status, free; no fork, no signals (`SIGINT` on Ctrl-C can be a plain kill) |

### Syscall subset

- **XCC's native libc** (`libsrc/unistd/_syscall.h` at the pinned commit) uses: read, write, open, close, stat,
  fstat, lstat, lseek, brk, ioctl, pipe, dup, getpid, fork, execve, exit, wait4, kill, getcwd, chdir, rename, mkdir,
  rmdir, unlink, chmod, getppid, time, clock_gettime, mkdirat, newfstatat. Its malloc grows with `sbrk`.
- **Native XCC itself needs processes**: the `xcc` driver runs cpp, cc1, as and ld with `fork`, `execvp`, `pipe` and
  `waitpid` (`src/xcc/main.c`). So "cc on ringzero emits ELF" needs fork/exec, or a patched single-process driver,
  or XCC's native stages built as WASI programs writing ELF through temp files. Lua built with XCC's libc needs only
  the file, time and brk calls (`os.execute` and `io.popen` already report no shell).
- **Host-built apps with musl** (the realistic way to ship rg, jq, sqlite3, lua, kibi natively) add at least
  `arch_prctl(ARCH_SET_FS)` and `set_tid_address` at startup (`__set_thread_area.s`, `__init_tls.c`), `mmap` for TLS
  and malloc (`mallocng/glue.h` also uses brk, madvise, mremap), plus per app: termios ioctls and window size (kibi),
  `getdents64` (ls, rg), `pread`/`pwrite`/`fsync`/`fcntl` locks (sqlite3), `exit_group`, `getrandom`. rg uses
  threads by default (`clone`): run it with `-j1` or add threads. **Estimate: 35-50 syscalls** for the five apps.

### Speed, effort, breakage, security, Unix fit

- **Speedup**: native code, so at least the Cranelift numbers (no wasm bounds checks). For cc it only helps if
  native XCC runs (see above).
- **Effort (estimate)**: 12-20 agent days: user mode, page tables and fault isolation 4-6; loader and auxv 1;
  syscall layer over `fs.rs`, reusing the WASI host code's semantics 4-6; per-app bring-up 2-4; tests 1-2. More for
  fork/exec.
- **What breaks**: nothing existing (an addition); but every app ships twice or moves, and app builds need a musl
  cross toolchain on the build box.
- **Security vs the WASI sandbox**: a hardware boundary instead of a software one: a bug in the app cannot reach
  kernel memory, and an interpreter bug is no longer in the trust base. The kernel must validate every user pointer
  (today wasmi checks every linear-memory access for us). The kernel half stays mapped (supervisor-only) in each
  process: on CPUs affected by Meltdown that needs KPTI to keep model weights and agent state unreadable. Today the
  wasm sandbox has no such hole, because the program never runs native code.
- **Agent policy layer**: the y/N gate (`Gate` in `wasm.rs`: ask before the first change to the filesystem in an
  agent run) moves to the syscall layer at the same points (create, truncate, first write, unlink, rename, mkdir),
  output capture for `run_wasm` becomes fd 1/2 to a buffer, the 10 s agent budget becomes the preemption deadline.
- **Unix fit**: the best of the three: real ELF in `/bin`, Linux syscall numbers, `/proc/PID` becomes possible.
  But T32's own condition is "only if WASI is not enough", and for speed alone it is not needed.

## Option 3: an in-kernel JIT

- **Wasmtime with Cranelift or Winch in no_std: not supported.** Both features require `std` (crate Cargo.toml)
  and need "a host operating system which supports creating executable memory pages on-the-fly"
  (stability-platform-support). `cranelift-codegen` alone is `#![no_std]` with `alloc`, but the wasm-to-CLIF
  translation lives in `wasmtime-cranelift`, which is std-only. So this means porting `wasmtime-cranelift` to
  no_std (upstream work) or writing a translator.
- **Winch** is ruled out in ring 0 without page-fault traps (above); with traps it would need
  `custom-native-signals` and `custom-virtual-memory`, i.e. the #PF/#DE handlers in `fault.rs` handing wasm faults
  to Wasmtime.
- **Compile latency** (EPYC, single-threaded, table above): Cranelift 92 ms for a 150 KB module, 4.7 s for 4.2 MB;
  Winch about 6x less. **Estimate** for cc.wasm (351 KB): 0.1-0.3 s per load with Cranelift unless cached in
  memory; a disk cache of JIT output would be ring-0 code written by the kernel to a writable place, which brings
  back the trust problem of Option 1 without the build-time hash.
- **W^X in ring 0**: the JIT writes code then flips it to RX; ring 0 can always flip it back, so W^X here only
  guards against accidental writes, not against a kernel-level attacker.
- **Risk**: a compiler bug (or a JIT-spray style input) is a kernel compromise, and the compiler itself (tens of
  thousands of lines) runs in ring 0 on untrusted input on every load.
- **Effort (estimate)**: 15-30+ agent days and an out-of-tree fork. It only adds value over Option 1 for modules
  compiled on the OS. Not recommended now.

## Recommendation and staged plan

1. **Stage 0, measure and fix the cheap things (1-3 days).** Run the daily-driving benchmark below for a baseline.
   Profile cc.wasm on the host; if the K&R allocator dominates, link the size-class allocator into cc.wasm. Then
   A/B the wasmi knobs on the bench (fuel cost, `Lazy` for big modules, the dispatch question, variance per M fuel)
   and take what is safe. Exit: the 5-10x gap between ringzero's wasmi and wasmi's published numbers is explained or
   closed.
2. **Stage 1, Wasmtime AOT for shipped /bin apps (5-8 days), keeping wasmi.** Start with cc.wasm and lua, behind a
   kernel parameter (`/sys/module/ringzero/parameters/wasm_aot`, default off until the bench and the XCC and Lua
   suites match wasmi's results). The .cwasm set is built by `make wasm-apps`/`make xcc` with one pinned `Config`
   and hash-checked by the kernel. Exit: same outputs as wasmi on the XCC suite (202/203) and Lua (24/28), SELFTEST
   PASS, unchanged state hash, bench speedup recorded.
3. **T32 stays parked** unless a workload needs what WASI cannot give (threads, mmap-heavy native code, real
   processes). It is the long-term isolation upgrade, not the speed fix.
4. **No in-kernel JIT.** Revisit only if Wasmtime gains no_std Cranelift upstream and OS-compiled programs become the
   slow path that matters.

### Open questions

- Why does wasmi's tail-call dispatch pass arguments on the stack on `x86_64-unknown-none`, and how much does
  portable dispatch cost here?
- How much of the cc time is the K&R allocator (profile pending)?
- Cost of fuel metering, of soft-float operators, and the source of the 3x run-to-run variance.
- Cost of Wasmtime's explicit bounds checks on x86-64 with no guard region (no published number found).
- Toolchain: bump to Rust 1.97, or which older Wasmtime fits 1.92 and still has the no_std native path.
- Whether any NASM engine path relies on XMM state across a call that could now run compiled wasm.
- Does Limine's mapping of the heap set NX today (so `publish_executable` must clear it), or is all memory executable?

## Daily-driving benchmark (to run later, on the build box, one QEMU at a time)

Measures what a user feels: program start, a small compute job, a query, a compile. Each command runs 3 times in
one boot; the timing is the kernel's own `[wasm] exit N in T ms ... F M fuel` line (from `Run::status`). The fuel
number is deterministic per input, so `T / F` separates engine speed from noise. Host reference: the same
commands under wasmtime.

### Files (generated on the host, copied to the data disk)

```sh
mkdir -p build/bench
cat > build/bench/fib.lua <<'EOF'
local function fib(n) if n < 2 then return n end return fib(n-1) + fib(n-2) end
local s = 0.0
for i = 1, 200000 do s = s + math.sqrt(i) * 0.5 end
local t = {}
for i = 1, 100000 do t[i] = tostring(i % 977) end
table.sort(t)
local p = {}
for i = 1, 20000 do p[#p+1] = string.format("%d:%x", i, i * 7) end
local str = table.concat(p, ",")
local c = 0
for _ in str:gmatch("%d+:") do c = c + 1 end
print(fib(25), math.floor(s), t[1], #str, c)
EOF
cat > build/bench/q.sql <<'EOF'
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<200000)
SELECT count(*), sum(x%7), max(length(printf('%08x',x))) FROM c;
CREATE TABLE t(a INTEGER PRIMARY KEY, b TEXT);
WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<50000)
INSERT INTO t(b) SELECT printf('row%d',x) FROM c;
SELECT count(*), sum(length(b)) FROM t WHERE b LIKE 'row1%';
EOF
python3 -c 'import json; print(json.dumps([{"k": i, "v": i % 97} for i in range(20000)]))' > build/bench/d.json
printf '#include <stdio.h>\nint main(void) { printf("hello %%d\\n", 42); return 0; }\n' > build/bench/hello.c
printf 'kibi bench\n' > build/bench/k.txt
cp build/xcc/src/tests/valtest.c build/bench/valtest.c
mmd -i build/disk.img ::/bench 2>/dev/null || true
mcopy -o -i build/disk.img build/bench/* ::/bench/
```

Needs `make wasm-apps`, `make xcc` and `make lua-src` (plus the Lua build of T185 for `/usr/src/lua/lua.wasm`)
already on the disk. Expected outputs come from the host run below; a ringzero run counts only if its output
matches.

### Boot (one call, baseline build of main)

```sh
make iso
# bash (uses arrays)
ROUND=(
  '!run ls /bin'
  '!run rg --version'
  '!run rg -c static /usr/src/lua/src'
  '!run jq -n 1'
  '!run jq "[.[] | .v] | add" /bench/d.json'
  '!run lua -v'
  '!run /usr/src/lua/lua.wasm -v'
  '!run lua /bench/fib.lua'
  '!run /usr/src/lua/lua.wasm /bench/fib.lua'
  '!run sqlite3 :memory: < /bench/q.sql'
  '!run cc -o /tmp/h.wasm /bench/hello.c'
  '!run /tmp/h.wasm'
  '!run cc -c -o /tmp/v.o /bench/valtest.c'
  '!run cc -Iusr/src/lua/rz -O2 -c -o /tmp/lvm.o usr/src/lua/src/lvm.c'
  '!run kibi /bench/k.txt' 'MON sendkey ctrl-q'
)
cd tools && TIMEOUT=1800 DISK=../build/disk.img python3 boottest.py ../build/ringzero.iso bios ../build/bench-base 8 \
  '!write /sys/module/ringzero/parameters/wasm_timeout 600' '/prefill 32' "${ROUND[@]}" "${ROUND[@]}" "${ROUND[@]}"
grep -n "SELFTEST\|STATE pos" ../build/bench-base/timed.log
grep -o "\[wasm\] [a-z].* in [0-9]* ms.*M fuel" ../build/bench-base/timed.log \
  | awk '{for(i=1;i<=NF;i++){if($i=="in")ms=$(i+1); if($i=="M")f=$(i-1)} print NR": "$0" | ms="ms" fuel_M="f}'
```

The kibi item sends Ctrl-Q right after the command, so its time is start, first draw and quit. Rows map to the
commands in order (16 per round); report the median of the 3 rounds per command, plus ms per M fuel.

### Host reference (same box, after the boot)

```sh
W="wasmtime run -W exceptions=y --dir build/bench::/bench --dir build/xcc/root/usr::/usr --dir /tmp::/tmp"
time $W build/wasm/coreutils.wasm ls /bench
time $W build/wasm/lua.wasm /bench/fib.lua
time $W build/wasm/sqlite3.wasm :memory: < build/bench/q.sql
time $W build/xcc/root/bin/cc.wasm -c -o /tmp/v.o /bench/valtest.c
```

(`--dir` maps follow XCC.md's host runs; the Lua XCC build needs the T185 lowering or `-W exceptions=y` per XCC.md,
and its paths under `/usr/src/lua` mapped the same way.) Each later stage reruns the same boot into
`build/bench-STAGE` and the table goes into its RESULT doc next to this baseline.

## Stage 0 results (T189)

Measured with the daily-driving benchmark above (2B q8 ISO, 8 vCPU KVM guest, BIOS, one boot per column, 3 rounds,
median), on the same main kernel in both columns: stage 0 changed no kernel code. Before: cc.wasm and XCC's libc as
on main, `/usr/src/lua/lua.wasm` built by T185. After: cc.wasm and libc with `tools/xcc/libc.patch`, Lua rebuilt on
ringzero by the new cc.wasm in the same boot. Both boots: SELFTEST PASS, `/prefill 32` state hash
`0x59a85b34408e94fc`.

| Command | Before (ms, M fuel) | After (ms, M fuel) | Speedup |
|---|---:|---:|---:|
| `ls /bin` | 88, 6 | 112, 6 | (same work) |
| `rg --version` | 80, 0 | 97, 0 | (same work) |
| `rg -c static /usr/src/lua/src` | 527, 30 | 626, 30 | (same work) |
| `jq -n 1` | 61, 22 | 61, 22 | (same work) |
| `jq "[.[] \| .v] \| add" d.json` | 808, 2,872 | 1,118, 2,872 | (same work) |
| `lua -v` / Lua built on ringzero `-v` | 26 / 30 | 25 / 30 | (same work) |
| `lua fib.lua` (host-built Lua) | 5,074, 10,493 | 4,794, 10,493 | (same work) |
| fib.lua, Lua built on ringzero | 4,704, 14,238 | 3,280, 14,258 | 1.4x |
| `sqlite3 :memory: < q.sql` | 4,068, 104,261 | 3,025, 104,261 | (same work) |
| `cc -o h.wasm hello.c` | 604, 10 | 54, 9 | **11x** |
| `cc -c valtest.c` (2,596 lines) | 7,692, 462 | 484, 239 | **16x** |
| `cc -O2 -c lvm.c` (Lua's VM) | 60,995 (39,611 to 87,854), 5,076 | 1,176, 757 | **52x** |
| Lua 5.4.8 build, 34 compiles + link | 840 s (T185) | 17.1 s, 7,043 M | **49x** |
| Lua official tests, 28 files | 15.0 s, 24/28 pass | 17.6 s, 24/28 pass | (same work, see below) |
| `kibi k.txt` | hangs (see below) | hangs | |

"Same work" rows run unchanged programs: their fuel is equal and their time moved with the build box's load
(other agents' guests and builds share it), which is the noise floor of this benchmark: 20 to 40% between boots
for the same fuel. Host reference (wasmtime 39, same box): lvm.c 1.53 s before, 0.06 s after; valtest.c 0.11 s
before, 0.03 s after; the Lua build 0.8 s after (about 8 s before).

### What changed and why

- **XCC's libc** (`tools/xcc/libc.patch`, applied by `tools/xcc.sh` to a clean checkout of the pinned commit; it
  is in both cc.wasm and every program cc links):
  - malloc, free, realloc: size classes (16, 24, 32, 48, ...: at most 1.5x the request), one free list each, O(1).
    The node CPU profile of cc.wasm compiling lvm.c had 68.6% of samples in `malloc` and 23.6% in `free` (K&R's
    list walk); after the patch the profile is spread over the preprocessor and compiler (`table_put` 8%,
    `malloc` 5%). Lua's own copy of this allocator in `tools/lua/rz/rz.c` (T185) is gone, Lua uses the libc's.
  - The second profile showed `fgetc` -> `fread` -> the FILE read hook per byte under `getline`, and the writes of
    the preprocessed text flushed at every newline. fgetc now takes the byte from the stream buffer, regular files
    are fully buffered (a terminal or pipe still flushes at newline), and fopen's buffers grow from 256 (read) and
    128 (write) bytes to 4 KiB. On ringzero this is the larger half of the gain: every WASI `fd_write` to a file
    is a FAT write and flush (`fs::write_file_at`), so cc's per-line writes cost far more than their fuel.
  - calloc checks `nmemb * size` for overflow; `brk` returns an error when `memory.grow` fails instead of handing
    out memory that does not exist.
  - F34's libc bugs: fread now returns a character pushed back by ungetc (Lua's files.lua:180 passes, the file
    now stops at line 248, `os.rename` over an existing file); strtod rejects `0x 2` and a hex `p` without digits
    (math.lua:480 and 484 pass, it now stops at 606: `2^i % 3`, XCC's fmod); printf `%.99f` of 1e308 writes all
    309 digits exactly (strings.lua:272 passes, it now stops at 273: strtod does not read that number back
    exactly, a correctly rounded strtod is not cheap). Still 24 of 28 test files, each failing later than before.
- **Preprocessor**: nothing left to fix cheaply. After the libc patch the profile has no hot spot above 9%.
- **kibi**: it asks the console for the cursor position (`ESC [6n`) and waits; the boot script's Ctrl-Q arrives
  before it reads keys, so the item hangs in both columns. Not a speed issue; left out of the table.

### wasmi configuration (host A/B, then checked on ringzero)

A host harness (wasmi 2.0.5 with wasmi_wasi, the kernel's fuel costs and recursion depth) ran cc.wasm (valtest.c),
cc.wasm (lvm.c) and Lua (fib.lua) in each configuration, 3 times, alternating. The box was shared, so differences
under about 20% are noise.

| Configuration | valtest.c | fib.lua | Note |
|---|---:|---:|---|
| portable-dispatch, 16 codegen units (the kernel today) | 690-770 ms | 3.4-4.8 s | |
| portable-dispatch, wasmi in 1 codegen unit | 550-760 ms | 3.2-4.8 s | no gain |
| portable-dispatch, fat LTO | 680-765 ms | 3.4-4.9 s | no gain |
| tail-call dispatch, 16 codegen units | stack overflow | stack overflow | handlers end in real calls |
| tail-call dispatch, wasmi in 1 codegen unit | 285-430 ms | 1.2-1.8 s | **about 2.5x faster** |
| any of the above, fuel off | within noise | within noise | fuel costs under about 15% |

- **Dispatch, the cause found.** wasmi's tail-call handlers take 9 arguments (`extern "sysv64"`: the store, ip,
  sp, mem0, mem0_len, instance, `ireg: u64`, `freg32: f32`, `freg64: f64`). With the hard-float ABI the two floats
  travel in XMM registers and one integer argument on the stack; on `x86_64-unknown-none` (soft-float) the floats
  are integer arguments too, so three go on the stack, and LLVM does not turn a call into a sibling call when it
  has to rewrite stack arguments. A kernel build with `auto-dispatch` and wasmi in one codegen unit confirms it:
  `i64_mul_rri` still pushes three arguments and ends in `call *0x10(%rax)`, so it would overflow as in M5b. The
  fix is either wasmi's `unstable` feature (Rust's `become`, a guaranteed tail call, nightly only; ringzero pins
  1.92 stable) or a hard-float kernel target; neither is a stage 0 change. Kept: `portable-dispatch`.
- **Fuel** stays on: it is how the budget, Ctrl-C and the low-heap check get control (`stop()` between slices of
  10 M fuel), wasmi has no epoch interruption, and turning it off saved less than the noise.
- **Codegen units / LTO**: no gain with portable dispatch; not changed.
- **Soft-float**: the interpreter itself is not slower on ringzero than on the host: fib.lua runs at 0.41-0.48
  ms per M fuel in both (host 4.3 s for 10,493 M fuel; ringzero 3.8 to 5.1 s), with its `math.sqrt` and float
  adds through soft-float. Not worth a hard-float target on this evidence alone; it matters again for tail calls.
- **Compilation mode**: `Lazy` instead of the default lazy translation saves 30 ms of the 146 ms startup of
  python3.wasm (31 MB) on the host; a bad function would trap when first called instead of failing the load. Not
  changed.
- **The 3x variance** is the file path, not the interpreter: lvm.c took 39.6, 61.0 and 87.9 s for the same 5,076
  M fuel (12 to 17 ms per M fuel, against 0.4 to 0.5 for fib.lua in the same boot), because each of cc's thousands
  of small `fd_write`s is a synchronous FAT write and flush whose cost follows the build box's disk load. With the
  buffered libc the same compile takes 1.18 to 1.67 s.

### What is left for stage 1

- The 5 to 10x gap of the study is now explained: on the host wasmi (portable dispatch) runs cc at the same speed
  per fuel as ringzero's wasmi for compute, and the rest was the program (malloc) and the per-write disk flush.
  What remains is interpretation itself: host wasmtime is still about 20x faster than wasmi on the patched cc.wasm
  (lvm.c 0.06 s vs 1.2 s). Stage 1 (Wasmtime AOT for shipped /bin apps) is the way to that.
- Tail-call dispatch (about 2.5x on the host) needs `become` (nightly) or a hard-float kernel: an option to weigh
  against Wasmtime AOT, not on top of it.
- `fs::write_file_at` flushes the FAT on every write: a program that writes a file in small pieces through its own
  unbuffered writes (not cc any more) still pays a disk flush per call. Flushing at close and fsync would be POSIX,
  but changes what survives a power cut mid-run; a separate decision.
- Lua: strtod exact for long inputs (strings.lua:273), fmod for large doubles (math.lua:606), rename over an
  existing file (files.lua:248), the cwd (attrib.lua:33).

## Sources

All accessed 2026-12-09.

| What | URL |
|---|---|
| Wasmtime platform support, no_std feature list, AOT-only, Pulley | https://docs.wasmtime.dev/stability-platform-support.html |
| Wasmtime minimal builds, custom platform, sizes, TLS | https://docs.wasmtime.dev/examples-minimal.html |
| Wasmtime release cadence | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/docs/stability-release.md |
| Wasmtime security (guard regions, explicit stack checks) | https://docs.wasmtime.dev/security.html |
| wasmtime-platform.h (embedder hooks) | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/examples/min-platform/embedding/wasmtime-platform.h |
| min-platform README, embedding (CustomCodeMemory, float ABI), host (precompile config) | https://github.com/bytecodealliance/wasmtime/tree/v51.0.1/examples/min-platform |
| wasmtime crate features (cranelift and winch imply std), MSRV 1.97 | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/crates/wasmtime/Cargo.toml , .../v51.0.1/Cargo.toml |
| Config docs: signals_based_traps, epoch_interruption, with_host_memory, legacy exceptions | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/crates/wasmtime/src/config.rs |
| Store: epoch_deadline_callback, UpdateDeadline | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/crates/wasmtime/src/runtime/store.rs |
| .cwasm compatibility checks | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/crates/wasmtime/src/engine/serialization.rs |
| Module::deserialize safety | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/crates/wasmtime/src/runtime/module.rs |
| cranelift-codegen is no_std + alloc | https://raw.githubusercontent.com/bytecodealliance/wasmtime/v51.0.1/cranelift/codegen/src/lib.rs |
| Crate versions (wasmtime 51.0.1, wasmi 2.0.5, cranelift-codegen 0.138.1) | https://crates.io/api/v1/crates/wasmtime (and wasmi, cranelift-codegen) |
| wasmi 2.0 changelog (new executor, dispatch, fuel, `unstable`) | https://raw.githubusercontent.com/wasmi-labs/wasmi/v2.0.5/CHANGELOG.md |
| wasmi features and build.rs (dispatch selection) | https://raw.githubusercontent.com/wasmi-labs/wasmi/v2.0.5/crates/wasmi/Cargo.toml , .../build.rs |
| wasmi Config (CompilationMode, default LazyTranslation) | https://raw.githubusercontent.com/wasmi-labs/wasmi/v2.0.5/crates/wasmi/src/engine/config.rs |
| wasmi README (mirrors the Wasmtime API) | https://raw.githubusercontent.com/wasmi-labs/wasmi/v2.0.5/README.md |
| Benchmark data (CoreMark, criterion) and runtime configs | https://github.com/wasmi-labs/wasmi-benchmarks (data/amd-epyc-7763, data/intel-xeon-platinum-8370C, runtimes/) |
| XCC at the pinned commit (malloc, stdio, syscalls, xcc driver) | https://github.com/tyfkda/xcc/tree/761375d2841ec3648dd3d53dd6a3b9a2f9e2eb55 |
| musl 1.2.5 startup and malloc syscalls | https://git.musl-libc.org/cgit/musl/tree/src/thread/x86_64/__set_thread_area.s?h=v1.2.5 , src/env/__init_tls.c, src/malloc/mallocng/glue.h |
| ringzero measurements | docs/research/XCC.md, docs/M5B_WASI_RESULT.md, kernel/src/wasm.rs |

## Stage 1 spike (T190): Wasmtime AOT in the kernel

(Superseded by "Stage 1 results" below: the feature is on by default and the hidden `!wt` command is gone, `!run`
picks the engine.) Branch-only spike behind the Cargo feature `wasmtime` (`make iso WASMTIME=1`), off by default. Goal: remove the
biggest risk of Stage 1 before the full task. Measured on the build box (AMD Ryzen AI 9 HX 370, KVM guest, 8 vCPU,
one QEMU at a time), 2026-12-09.

### Result: it links and runs

- `kernel/src/wt.rs`: Wasmtime 44.0.3, `default-features = false, features = ["runtime"]`, no Cranelift in the
  kernel. `!wt PATH.cwasm [ARGS...]` (hidden, feature builds only) deserializes a module, links a minimal WASI
  preview1 subset (args, environ, clock_time_get, random_get, fd_write to the console, fd_fdstat_get,
  proc_exit; every other import returns ENOSYS) and calls `_start` on the private 1 MiB run stack.
- `tools/wtc`: host precompiler (`wtc IN.wasm OUT.cwasm`), `Config::target("x86_64-unknown-none")`, SSE3, SSSE3,
  SSE4.1, SSE4.2 and FMA enabled so compiled code makes no float libcalls. Both sides include
  `kernel/src/wt_config.rs` (no virtual memory: `memory_reservation(0)`, `memory_guard_size(0)`,
  `memory_init_cow(false)`, `signals_based_traps(false)`; `epoch_interruption(true)`), so the tunables recorded in
  a .cwasm always match the loader.
- It linked on the first try: the only symbols the kernel provides are `wasmtime_tls_get`/`wasmtime_tls_set` (one
  static pointer: wasm runs on the BSP only) and `wasmtime_page_size`; `nm` shows no undefined symbols. No C helpers
  are built for this target (Wasmtime's build.rs skips them without a supported OS or `debug-builtins`).
- Boot log (`!wt /bench/wtbench.cwasm hello a b`): `hello from wtbench (4 args)`, then
  `[wt] exit 0 in 15.008 ms (load 0.147 ms, link+instantiate 0.088 ms, run 14.772 ms)`. The hello's 15 ms is
  console output: wasmi's `!run /tmp/h.wasm` (one `printf`) also takes 15 ms.
  `hello-c.cwasm` and `hello-xcc.cwasm` (the shipped test apps) load and run but exit 1 at their file round trip,
  because `path_open` is ENOSYS in the spike's WASI subset: expected, T190 ports the real WASI layer.
- Default build unchanged: the same tree without the feature boots with `SELFTEST PASS` and `/prefill 32` state
  `kv+deltanet fnv 0x59a85b34408e94fc` (logits `0xf5b49508f720238c`); the feature build gives the same two lines.

### Toolchain and versions

| Wasmtime | rust-version | |
|---|---|---|
| 51.0.1 | 1.97 | needs a bump of 5 releases |
| 45.0.3 | 1.93 | |
| **44.0.3** | **1.92** | newest that builds with the pinned 1.92.0 (verified in `kernel/rust-toolchain.toml`); used |

Wasmtime 44 already has everything the spike needs: `Config::with_custom_code_memory` (`CustomCodeMemory`),
`x86_float_abi_ok`, `detect_host_feature`, `signals_based_traps(false)`, `epoch_interruption`, `with_host_memory`.
No toolchain bump is needed for Stage 1, so its cost was not measured. Staying on 44 means taking its patch
releases only; a later move to a newer Wasmtime is a toolchain bump plus recompiling every .cwasm.

### Kernel hooks and mem.rs

| Hook | Spike | For T190 |
|---|---|---|
| TLS pointer | static `AtomicPtr` (one run at a time, BSP) | same |
| executable code | `CustomCodeMemory`: `publish_executable` makes the 4 KiB pages of `.text` read-only and executable (`mem::protect`, splitting the 2 MiB arena pages with the same code as `unmap_page`, now shared as `leaf_4k`), `unpublish_executable` makes them writable before the heap reuses them | the page-table pool is 256 KiB (64 tables) and each 2 MiB heap page that ever held code stays split: reserve one pre-split code region instead |
| W^X | works: the boot reports `CR0.WP=1 EFER.NXE=1`, so read-only binds ring 0 too | **the arena (kernel heap included) is mapped `0x83`, without NX: all heap data is executable today.** Set bit 63 on the arena map (NXE is on) so only published code runs |
| linear memory | plain heap allocation (wasmtime's no-VM `Vec`) | `with_host_memory` into the wasm slot |
| traps | explicit checks in the code (`signals_based_traps(false)`), trap unwinding by frame pointers | same; no #PF/#DE handler involved |
| Ctrl-C, budget | not enforced: the epoch never advances (the TSC-deadline timer, vector 0xF1, only wakes the idle BSP and is EOI-only) | a Rust handler on a periodic timer while wasm runs calls `Engine::increment_epoch`; `epoch_deadline_callback` checks Ctrl-C and the budget. The spike's numbers already include the deadline checks |
| floats | compiled code uses XMM in ring 0; the kernel's Rust is soft-float | nothing seen; wasm and the NASM engine do not interleave on the BSP |

### Speed (same boot, same module, median of 5 alternating runs)

`wtbench` (`tools/wtbench`, Rust, wasm32-wasip1, 108 KB; .cwasm 700 KB) times each kernel itself through
`clock_time_get`, so both engines are measured the same way. Checksums match on every run of both engines.

| Kernel | wasmi 2.0.3 | Wasmtime 44 AOT | speedup |
|---|---:|---:|---:|
| list (linked-list insert sort + find) | 46.6 ms | 2.85 ms | 16.3x |
| matrix (120x120 i32) | 36.4 ms | 2.67 ms | 13.6x |
| state (CoreMark state machine) | 89.6 ms | 12.2 ms | 7.3x |
| crc (CRC16, 4 M bytes) | 667.5 ms | 40.1 ms | 16.6x |
| floats (f64 sqrt/sin loop) | 1988 ms | 138.2 ms | 14.4x |
| hostcall (clock_time_get via `Instant::elapsed`) | 399 ns/call | 83 ns/call | 4.8x |
| **total** | **2892 ms** | **298.8 ms** | **9.7x** |

Load cost of the .cwasm: 0.11-0.16 ms deserialize, 0.06-0.09 ms link and instantiate. One Wasmtime run of five was
30% faster on every kernel (214 ms), and wasmi's total ranged 2737-3090 ms: the CPU has two core types, so
variance comes from where the vCPU lands; the medians are stable.

### Size

Kernel ELF `.text` 5,292,094 -> 5,873,390 bytes (**+581 KB**), stripped ELF +582 KB, ISO +0.8 MB. This includes
the `runtime` feature's Pulley interpreter (the `runtime` feature always pulls it in).

### Coexistence

In the same boot as the `!wt` runs: `!run ls /bin`, `!run lua -v`, `!run jq -n 1+1`, `!run echo still wasmi` and
the wasmi bench runs all work; `!wt` after them works again. A second boot with XCC on the disk: `!run cc -o /tmp/h.wasm /bench/hello.c` (608 ms, 10 M fuel),
`!run /tmp/h.wasm` prints `hello 42`, then `!wt /bench/wtbench.cwasm hello`, then the cc-built program again and a
second cc compile (595 ms) and run: all exit 0. GUI app tabs use the same `wasm::run` path (`panel_run`), which the
feature does not touch.

### Ring 0 vs ring 3

Wasmtime's compiled code does not stay inside the module: it reads the `VMContext` and the store's runtime state
(tables, memory definitions, the epoch deadline), and calls the runtime directly for libcalls (memory.grow, table
ops, raising a trap) and for every host function (the wasm-to-array trampoline is a native call into Rust). Running
only the code in ring 3 would make each of those a privilege switch, which Wasmtime has no support for. Ring 3
therefore means the whole runtime, the store and a WASI shim in a user process, with WASI calls becoming syscalls.

| | ring 0, hash-pinned .cwasm | ring 3 process |
|---|---|---|
| what it needs | this spike + WASI port + epoch tick + hash manifest | T32's core (user segments, TSS `rsp0`, `syscall`/`sysret`, a user address space, ring-3 fault kill) plus a user-mode build of Wasmtime with its own allocator, and the WASI layer as a syscall layer that validates user pointers |
| effort (estimate) | 5-8 days (T188 estimate, the risky part now done) | 5-8 days + 8-12 days |
| cost per WASI call | 83 ns measured (direct call) | + one syscall round trip: **57 ns** measured for `getppid` under Linux on the same CPU (no KPTI: not affected by Meltdown), so about 140 ns (estimate), still about 3x below wasmi's 399 ns |
| compute | as measured | the same: no transitions inside wasm code |
| a bad .cwasm or a Cranelift miscompile | kernel compromise; mitigated by trusting only .cwasm files whose SHA-256 is built into the kernel, stored where programs cannot write, and W^X on code pages | contained in the process (the kernel half is supervisor-only) |

**Recommendation for T190: ring 0 with hash-pinned .cwasm.** The .cwasm files are built on the build box from the
same sources as the kernel, so pinning them makes them as trusted as the kernel image itself; the remaining risk is a
Cranelift miscompile, the same class of risk as a rustc miscompile of the kernel. Ring 3 costs about twice the work
for no speed gain and pays off only together with T32 (native ELF): do it there, and move the Wasmtime runtime into
that user process then.

### Blockers and work list for T190

None blocking. In order: port wasm.rs's WASI host layer to Wasmtime's `Linker`/`Caller` (the spike's subset is
not enough for file programs); epoch tick on a timer while wasm runs; SHA-256 manifest of the .cwasm set built into
the kernel, files under /var/lib/ringzero; NX on the arena and a dedicated pre-split code region; linear memory in
the wasm slot; `wtc` run by `make wasm-apps` and `make xcc`; XCC modules with legacy exceptions lowered on the host
before precompiling (or left on wasmi); `!run` picks the .cwasm when one matches, else wasmi.

## Stage 1 results (T190)

Wasmtime 44.0.3 (runtime only) runs every shipped app in ring 0 from a `.cwasm` precompiled on the build box; wasmi
stays for programs built on the OS and as the fallback. Measured on the build box (AMD Ryzen AI 9 HX 370, KVM guest,
8 vCPU, BIOS, 2B q8 ISO, one QEMU at a time), 2026-12-10.

### How it works

- **Build** (`make cwasm`, run by `make wasm-apps` and `make xcc`): `tools/cwasm.sh` compiles each `build/wasm/*.wasm`
  and `cc.wasm` with `tools/wtc` (Cranelift, target `x86_64-unknown-none`, SSE4.2 + FMA, the `kernel/src/wt_config.rs`
  settings; XCC's legacy exceptions lowered first by the kernel's own `wasm_eh.rs`) and writes `build/cwasm/manifest.txt`,
  `NAME WASM_SHA256 CWASM_SHA256` per app. The disk gets the .cwasm files in `/var/lib/ringzero/cwasm` (WASI programs
  cannot write there). The kernel build embeds the manifest (`RINGZERO_CWASM`), so the ISO is built after the apps;
  `make beta` now builds the disk first. Compiling the 12 apps takes 45 s; the output is byte-identical between runs.
- **Run** (`wasm.rs` `engine`): the kernel hashes the program's .wasm (cached by path, size and mtime), looks the hash
  up in the manifest, reads `NAME.cwasm` into the code region, checks its SHA-256 against the pinned one and
  deserializes it in place (`Module::deserialize_raw`). No entry, a missing file, a refused hash, or
  `/sys/module/ringzero/parameters/wasm_engine` = `wasmi`: the program runs on wasmi. The status line ends in
  `wasmtime` instead of `N M fuel`.
- **WASI**: `kernel/src/wasi.rs` holds the host functions once; each engine gives them the guest memory and the
  host state through a small trait (`Cx`) and registers the same list (`link_wasi!`). hello-c and hello-xcc pass
  their file round trip on Wasmtime, rztest 24/24.
- **Ctrl-C and the budget**: while Wasmtime runs, interrupts are on and the BSP's TSC-deadline timer fires every 10 ms;
  its handler advances the engine's epoch, and the deadline callback (at loop headers and function entries) runs
  `wasi::stop()`, the same check wasmi makes between fuel slices. `smp::idle_wait` keeps interrupts as they were.
  Measured: `lua -e "while true do end"` and `python3 -c "while True: pass"` stop at 3,001 and 3,007 ms with a 3 s
  budget, and on Ctrl-C (sent after 3 and 4 s) at 2,961 and 3,971 ms.
- **Trust**: a .cwasm is native code in ring 0, trusted because its SHA-256 is built into the kernel. Tamper test: one
  flipped byte in `lua.cwasm` gives `wt: .../lua.cwasm: SHA-256 0ffbd2... is not the pinned e404c2...: refused` and
  `!run lua -v` (and the agent's `run_wasm(path=lua, args=-v)`) runs on wasmi. The hash is taken on every load into
  the code region. SHA-256 uses the CPU's SHA extensions in a small assembly loop (`kernel/src/sha256.rs`, checked at
  boot against sha2): sha2's own SHA-NI path is never taken in the kernel, because cpufeatures answers false on
  `target_os = "none"` and LLVM cannot lower SSE intrinsics on a soft-float target. 57 MB: 150 ms -> 44 ms.

### Memory

- **NX**: the arena (kernel heap, buffers, stacks, the wasm slot) and the model mappings now carry NX (EFER.NXE is on
  at boot on every CPU, Limine sets it). Nothing executes from them; the GPU engine has its own executable mapping.
- **Code region**: 192 MiB of the arena (`RINGZERO_CODE_MIB`), split to 4 KiB pages once at boot (96 page tables).
  A .cwasm is read straight into it; at publish its `.text` pages become read-only + executable, at unpublish
  writable + NX again (`mem::protect`, only inside the region). The page-table pool grew from 64 to 256 tables
  (1 MiB): the spike split heap pages for every load and never merged them, which would have run out. Modules stay
  cached (LRU): all shipped .cwasm files together are about 180 MiB, so a session reads and hashes each one once. The
  first 96 MiB version reloaded coreutils (57 MiB) in every benchmark round. Limitation: the HHDM alias of the region's
  physical pages stays writable (only kernel code could use it).
- **Linear memory**: the wasm slot (256 MiB), through `Config::with_host_memory`; it never moves.

### Bounds checks: explicit, with a fixed memory

Without virtual memory and a fault handler in ring 0, guard pages are not available: every access is checked in the
compiled code. Cost measured on the host (same CPU, wasmtime 39 CLI, precompiled, epoch interruption on, median of 5):

| Program | guard pages | explicit checks, memory may move | explicit, traps by signal | explicit, fixed 256 MiB memory |
|---|---:|---:|---:|---:|
| wtbench | 139.2 ms | 1.04x | 1.03x | 1.04x |
| `lua fib.lua` | 207.0 ms | 1.75x | 1.32x | **1.36x** |
| `sqlite3 q.sql` | 148.2 ms | 1.78x | 1.70x | **1.74x** |
| `jq add d.json` | 62.9 ms | 1.20x | 1.26x | **1.18x** |
| `cc -O2 -c lvm.c` | 82.3 ms | 1.16x | 1.14x | **1.11x** |
| `cc -c valtest.c` | 31.7 ms | 1.16x | 1.14x | **1.12x** |

(A first harness run without a growth reservation copied the whole memory on every `memory.grow`, up to 8x: an
artifact the kernel's fixed slot never has.) Chosen: explicit checks with `memory_reservation` = 256 MiB and
`memory_may_move(false)` (`wt_config.rs`): the slot is fixed, so the compiled code can keep the memory base in a
register; each access is still checked against the current length. In the kernel, the same apps with the
"may move" config: `lua fib.lua` 458 / 432 ms against 211 / 213 ms (two boots each), cc and jq within boot noise.
Guard pages would save the remaining 1.1 to 1.7x but need a 4+ GiB reserved region per memory, a #PF handler that
turns a fault in wasm code into a trap, and unwinding from it: not worth it before ring 3 (T32) brings page faults
for programs anyway.

### Stage 0 (wasmi) vs stage 1 (Wasmtime), same boot

The stage 0 benchmark, one boot, 3 rounds on each engine alternating (`wasm_engine` switched between rounds), median.
Wasmtime times are warm (module cached); first runs after boot are in the next table.

| Command | wasmi (ms) | Wasmtime (ms) | Speedup |
|---|---:|---:|---:|
| `ls /bin` | 119 | 48 | 2.5x |
| `rg --version` | 100 | 74 | 1.4x |
| `rg -c static /usr/src/lua/src` | 601 | 502 | 1.2x |
| `jq -n 1` | 47 | 16 | 2.9x |
| `jq "[.[] \| .v] \| add" d.json` | 987 | 68 | **14.5x** |
| `lua -v` | 28 | 14 | 2.0x |
| `lua fib.lua` (shipped Lua) | 3,498 | 202 | **17.3x** |
| `sqlite3 :memory: < q.sql` | 2,578 | 422 | **6.1x** |
| `cc -o h.wasm hello.c` | 43 | 38 | 1.1x |
| `cc -c valtest.c` (2,596 lines) | 429 | 93 | **4.6x** |
| `cc -O2 -c lvm.c` | 1,180 | 169 | **7.0x** |
| `python3 -c "print(sum(range(10**6)))"` | 2,136 | 99 | **21.6x** |
| Lua built on ringzero (`/usr/src/lua/lua.wasm`), fib.lua | 3,131 | 4,245 | wasmi in both (not pinned): boot noise |
| `/tmp/h.wasm` (made by cc) | 14 | 16 | wasmi in both |

Short commands gain least: their time is file I/O and the console. `rg -c` is FAT reads. Boot-to-boot noise on this box
is 20 to 40% (two core types); the columns above share one boot.

First run of an app after boot (read + SHA-256 + deserialize, then the run):

| App | .cwasm | read | SHA-256 | deserialize | first run total |
|---|---:|---:|---:|---:|---:|
| coreutils (`ls /bin`) | 56,937 KiB | 81 ms | 44 ms | 0.9 ms | 221 ms |
| python3 | 38,352 KiB | 53 ms | 29 ms | 0.8 ms | 400 ms |
| jq | 28,019 KiB | 24 ms | 21 ms | 0.5 ms | 87 ms |
| rg | 22,084 KiB | 20 ms | 17 ms | 0.5 ms | 139 ms |

### File writes: the disk flush at close (user decision)

Until T190 every WASI write to a file ended with fatfs's flush: the directory entry and then the virtio cache flush,
which QEMU turns into a host fsync. Now `blk::defer_flush` keeps the directory entry write (so a stat or a second
open sees the new size) and skips the cache flush during a run; `fd_close`, `fd_sync`, `fd_datasync`, the end of the
run, and `fs::sync` (`!sync`, poweroff, reboot, hibernation) flush it. The data reaches the device at each write
(the driver is write-through); what a power cut can now lose is data a program wrote but did not close or sync yet,
the same contract as a Unix page cache. A kernel panic loses nothing extra: the host already has the writes.

Programs that write in small pieces, same data disk, the T189 kernel (flush at every write) against T190; both run on
wasmi except where noted:

| Program | Before | After | Speedup |
|---|---:|---:|---:|
| 5,000 unbuffered `write()`s (`smallw.c`, built on ringzero by cc) | 18.9 s (8.5 to 27.4) | 1.6 s | **11.6x** |
| stage 0's `cc.wasm` (XCC's old libc, a write per line), `-c valtest.c` | 7.7 s | 2.2 s | **3.5x** |
| `sqlite3 /fl/t.db < ins.sql`, 300 autocommit inserts (each commit fsyncs) | 12.9 s | 7.2 to 7.8 s | 1.7x |
| the same on Wasmtime | | 6.8 to 7.3 s | |

Read back: in the same boot `sha256sum` gives `8e93da38...` for the 5,000 lines (the host's value) and the same
`v0.o` hash on both kernels; after a reboot on the same disk (files in `/fl`: a fresh boot empties `/tmp`) both
hashes are unchanged and both databases return `300 | 44850`.

### Stress test

240 consecutive runs in one boot (20 rounds of `ls /bin`, `lua -e`, hello-c, `jq -n`, a cc compile, its program on
wasmi, `rg --version`, `sqlite3 :memory:`, `qjs -e`, `python3 -c`, `echo`, hello-xcc), `/proc/meminfo` after
every round: no failure (hello-c and hello-xcc exit 2 by design), no panic, 10 module loads in all.

| After round | MemFree | KernelHeapFree | PageTables | WasmCodeUsed |
|---:|---:|---:|---:|---:|
| 0 (before) | 507,953 kB | 196,518 kB | 428 kB | 0 kB |
| 1 | 507,953 kB | 194,830 kB | 428 kB | 173,508 kB |
| 2, 3, 5, 10, 15, 20 | 507,953 kB | 194,830 kB | 428 kB | 173,508 kB |

The 1.7 MB of heap is the 10 cached modules' metadata, taken in the first round and never again; the page tables
(107 of 256, 96 of them the pre-split code region) do not grow. A first stress boot of 228 runs gave the same.

### Test matrix

| Check | Result |
|---|---|
| SELFTEST | PASS on every boot |
| `/prefill 32` (default build, base 2B) | `kv+deltanet fnv 0xe859887b6c814ea3`, logits `0x2f0359d1a60091ce`, pos 1949: main's value since T187's prompt change (docs/research/XCC.md); on the same disk the T189 kernel gives the pre-T187 `0x59a85b34408e94fc` at pos 1915 |
| XCC suite (cc on Wasmtime, the test programs on wasmi) | the same three differences as T189's run, scored by `tools/xcc_tests.py`: 202/203 as counted in XCC.md (Basic 11 and longjmp better than the host, the file test's cwd check fails) |
| Lua official tests (`/usr/src/lua/lua.wasm`, built on ringzero, wasmi) | 24/28, 20.1 s |
| rztest, hello-c, hello-xcc, hello-rs | 24/24; file round trip ok; exit 2, 2, 7 as designed |
| Agent `run_wasm` | `lua -v` (wasmi fallback in the tamper boot), `jq -n 6*7` on Wasmtime: 42 |
| GUI (`gui` on the command line) | desktop up; gspanel (the events and files panels, run every second with a 200 ms budget) loads its .cwasm once and runs on Wasmtime; `hello-rs gui` draws its app tab |
| Kernel size (feature on vs `WASMTIME=0`, same tree) | `.text` 4,325,162 -> 4,907,738 B (+583 KB), `.rodata` +197 KB, stripped ELF +783 KB |

### Default on

The feature is on by default (`WASMTIME ?= 1`): without .cwasm files on the disk or a manifest in the kernel nothing
changes (every program runs on wasmi), with them the shipped apps run 2 to 20x faster. The cost is the kernel size
above, the 192 MiB code region (2B 6 GiB guest: 508 MiB of arena still free), and native code in ring 0 trusted by
hash. `make iso WASMTIME=0` builds a kernel without Wasmtime (still with the shared WASI layer, NX and the deferred
flush).

### Open issues

- The pin binds an app to the ISO: a new .wasm needs a new ISO (`make cwasm` + `make iso`); with an old ISO it runs
  on wasmi. Installing apps without a new kernel would need a signature (a key in the kernel) instead of a hash list.
- A changed .wasm with the same size and FAT mtime (2 s resolution) within one boot keeps its old hash from the cache,
  so the old pinned .cwasm would run for it. The .cwasm itself is hashed on every load.
- `memory_reservation` is a fixed 256 MiB in `wt_config.rs`: a kernel built with a smaller `RINGZERO_WASM_MIB` still
  works (the slot never moves), but a .cwasm from one Wasmtime config does not load in another (rebuild both).
- Wasmtime's stack limit is its default 512 KiB of the 1 MiB run stack; deep recursion traps with "call stack
  exhausted" where wasmi allowed 16,384 frames.
- 4B editions were not booted with this kernel here (the 4B files on the box are an old format).

