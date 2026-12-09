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
