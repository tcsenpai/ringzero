# XCC: a C compiler on ringzero (T53, T183, T184, T185)

[XCC](https://github.com/tyfkda/xcc) (MIT) has a WebAssembly backend, `wcc`: preprocessor, C compiler and linker in
one program that writes wasm32-wasip1 modules directly and links its own small libc. Built by itself as a WASI
program (`cc.wasm`), it needs no exec of cpp, cc1, as or ld, so it fits ringzero's WASI runtime (wasmi 2.0.3).

Pinned: XCC commit `761375d2841ec3648dd3d53dd6a3b9a2f9e2eb55` (2026-11-28, `wcc version 0.1.13`). Nothing of XCC is
kept in this repository: `tools/xcc.sh` clones that commit and builds it, `make xcc` copies the result onto the
data disk with XCC's license.

## T183: host spike

Build: `make wcc` (native wcc with the host cc, then XCC's libc with wcc and `llvm-ar`), then `make wcc-gen2` (wcc
compiles wcc into `cc.wasm`). On the build box both take a few seconds.

| Artifact | Size |
|---|---:|
| `cc.wasm` | 351,630 bytes (sha256 `5a62610f...8240b`) |
| `lib/wlibc.a` | 76,792 bytes |
| `lib/wcrt0.a` | 1,130 bytes |
| `include/` | 31 headers, 31.8 KB |
| hello.c compiled by cc.wasm | 10,889 bytes |

How cc.wasm finds its files: the root is fixed at `/usr` in `src/wcc/wcc.c`. Headers come from `/usr/include`, the
start code and libc from `/usr/lib/wcrt0.a` and `/usr/lib/wlibc.a`, both as directories the WASI host must provide
(nothing is embedded). Every compile goes through `/tmp`: `tmpfile()` holds the preprocessor output (create
`/tmp/tmpXXXXXX`, unlink it, use the open fd) and a link writes `/tmp/xcc-XXXXXX.o`, removed at exit.

Paths: XCC's libc has its own cwd, `.` at start, and matches paths against the preopened directory names: an
absolute path needs a preopen named `/`, a relative one a preopen named `.`.

WASI imports of cc.wasm (14, all of them implemented by ringzero before this work): `args_get`,
`args_sizes_get`, `fd_close`, `fd_filestat_get`, `fd_prestat_dir_name`, `fd_prestat_get`, `fd_read`, `fd_seek`,
`fd_write`, `path_filestat_get`, `path_open`, `path_unlink_file`, `proc_exit`, `random_get`. A hello world built
by it imports 8 (`fd_read`, `fd_write`, `fd_seek`, `fd_filestat_get`, `fd_close`, `args_sizes_get`, `args_get`,
`proc_exit`).

Under wasmtime 39.0.1 (`--dir` for /usr/include, /usr/lib, /tmp and the sources) cc.wasm compiles hello.c in
10 ms and the output runs.

## T184: on ringzero

Disk layout (`make xcc`, Unix places):

| Path | Content |
|---|---|
| `/bin/cc.wasm` | the compiler: `!run cc ...` (a bare NAME is `/bin/NAME.wasm`) |
| `/usr/include/` | XCC's headers |
| `/usr/lib/wcrt0.a`, `/usr/lib/wlibc.a` | start code and libc |
| `/usr/share/licenses/xcc/LICENSE` | XCC's MIT license |
| `/tmp` | already there (the kernel's tmp directory) |

```
!run cc -o /t/hello.wasm /t/hello.c
!run /t/hello.wasm a b
hello from wcc 3
```

### WASI gaps found and fixed (kernel/src/wasm.rs, fs.rs)

| Gap | Symptom | Fix |
|---|---|---|
| unlink of an open file | `cc -c` trapped (out of bounds memory access): `tmpfile()` unlinks its file and keeps using the fd; ringzero deleted the file, the next write by fd failed and cc read back nothing | POSIX semantics: the name is gone at once for the program (open and stat say ENOENT), the data stays usable through the open fds and the file is deleted at the last close, or at the end of the run |
| no `.` preopen | `!run cc -o t/x.wasm t/x.c` could not open relative paths: XCC's libc only resolves them through a preopen named `.` | fd 4 is a second preopen, `.`, the working directory: `/`, the same as `PWD=/`. wasi-libc programs (Rust, wasi-sdk, CPython) resolve relative paths against their own cwd `/` and keep using fd 3 |
| write past the end of a file | (found reading the code) the zeros of a write past the end were written at the handle's position, not at the end | the gap starts at the end of the file |

Checked and fine as they were: argument passing, clocks, memory growth (cc.wasm grows from 64 KiB to at most
5.6 MiB here, the cap is 256 MiB), `fd_readdir` (not used by cc.wasm), large writes (cc.wasm writes through
stdio buffers; the largest output, gen3cc.wasm at 358,615 bytes, came out byte-identical to the host's).

### Left out

| Missing | Effect | Why |
|---|---|---|
| a working directory other than `/` | a program sees `.` as `/`; XCC's file test stats `tests` in its own directory and fails that one check | ringzero's shell has no `cd`; `!run` runs every program in `/` |
| recreating a name unlinked while open | returns EEXIST until the last fd closes | FAT keeps the file under its name until then; no program in the suite does it (code comment marks the shortcut) |

## XCC's own test suite: host vs ringzero

XCC tests wcc with bash scripts (`tests/test.sh` through `test_sub.sh`, `tests/example_test.sh`) and make targets
(`valtest`, `dvaltest`, `fvaltest`, the libc tests in `libsrc/tests`). ringzero has no bash and no exec, so
`tools/xcc_tests.py` splits the suite into its compiles and runs:

1. `record`: runs XCC's own harness on the host with cc.wasm as the compiler and every compile and run under
   wasmtime 39.0.1 (`-W exceptions=y`), all paths made absolute under `/xcc`. It records each command line, the
   piped source, the exit status and the output, and the harness's verdict per test.
2. `stage`: the sources and the command list for ringzero (`!run cc ... < /x/N.c`, `!run /xcc/...wasm`).
3. The commands are typed at the ringzero prompt by `tools/boottest.py`; `score` compares each compile (success
   or failure), each run (exit status and output) and the mandelbrot image read back from the disk with the
   host's results.

243 compiles and runs, 203 tests (the harness's test.sh and example tests one by one; valtest, dvaltest,
fvaltest and each libc test file as one test each, their hundreds of checks inside).

| | Pass | Fails |
|---|---:|---|
| host, wasmtime 39.0.1 | 201 / 203 | `return void` (expects exit 169: wasmtime refuses exit statuses of 126 and above), longjmp (needs legacy exceptions) |
| ringzero, wasmi 2.0.3 | 201 / 203 | file test (1 check of its 5 groups: the cwd, above), longjmp (exceptions, above) |
| ringzero, T185 (exceptions lowered) | 202 / 203 | file test only (the cwd). longjmp passes: all 6 groups, exit 0 |

240 of the 243 commands give the same result on both; the other 3 are the runs of `return void` (ringzero exits
169 and passes), the file test and the longjmp test. The mandelbrot example writes a 196,623-byte image identical to
the reference.

## Speed

ringzero 2B q8 ISO, 8 vCPU KVM guest, wasmi interpreter; host: wasmtime (JIT) on the same box.

| Compile | ringzero | host wasmtime |
|---|---:|---:|
| hello.c (with stdio.h) | 590-660 ms | 10 ms |
| tests/valtest.c (2,596 lines) | 8.7 s | 122 ms |
| a test.sh case (one small function) | 60-130 ms | |

The whole suite (243 commands) runs in about 140 s on ringzero, most of it prompt round trips.

## Self-host (stretch)

On ringzero cc.wasm compiled XCC's own wcc (27 files with XCC's `wcc-self-hosting` flags: `-ansi -std=c11
-pedantic -Wall -Wextra -Werror -O2 -g3 ...`, then the link) into `/usr/src/xcc/gen3cc.wasm`: every step exit 0,
132.8 s of compile time in all (largest file 6.9 s), 1.1 s for the same 27 steps under wasmtime on the host.
gen3cc.wasm then compiled hello.c on ringzero (683 ms) and the result ran.

gen3cc.wasm is 358,615 bytes, byte-identical to the one the host builds from the same sources at the same paths
(sha256 `1c0c5678...22842`). It differs from cc.wasm (351,630 bytes) because the sources sat under `/usr/src/xcc`
instead of `src/`: `assert()` keeps `__FILE__`.

## T185: exceptions and Lua

### setjmp/longjmp: legacy exceptions lowered at load time

wcc compiles `setjmp` to `try ... catch $__c_longjmp ... end` (inside a `block`/`loop` that re-runs the setjmp
point) and `longjmp` to `throw $__c_longjmp`, the payload the jmp_buf address; a mismatched env does `rethrow 1`.
No `delegate`, no `catch_all`, one tag of type `(i32)`.

- wasmi: no release has exception handling (2.0.5, 2026-12-02, and the main branch: `exception-handling` is
  planned, tracking issue wasmi-labs/wasmi#1137; the crate panics on a tag import or export). Neither the legacy
  instructions nor the new exnref ones load. So a newer wasmi does not help, and a newer XCC that emitted exnref
  would not either.
- Adding exceptions to wasmi itself (a fork): its translator compiles wasm to a register IR, so `try` needs handler
  ranges in the IR, a new unwinding path through the executor's frames and register stack, and the tag section in
  the module and validation. Estimate: 3 to 5 days of agent work, plus a fork to keep in step with wasmi. Over the
  2-day limit, not started.
- What was done instead: `kernel/src/wasm_eh.rs` (about 490 lines) rewrites such a module to plain wasm before
  wasmi sees it. Two new globals hold the pending exception (tag + 1) and its i32 payload. `throw` sets them
  and branches to the innermost enclosing catch of the function, or returns with zero results; after a call to a
  function that may throw (a fixed point over the call graph: it throws, calls through a table, or calls one that
  may throw) and after every `call_indirect`, a check does the same. `try BODY catch HANDLER end` becomes
  `block block BODY br 1 end <catch path> HANDLER end`, with the other branch depths renumbered for the added block.
  The catch path compares the tag (no match: on outward), keeps tag and payload in two new locals for `rethrow`,
  clears the global and pushes the payload. An exported `_start` gets a wrapper that traps if an exception escapes
  it. A module without a tag section is loaded as it is, byte for byte: every existing program is unaffected.
  The cost is a global read and a branch after each call that may throw, in modules that use exceptions only.
- Checked on the host first with the same file (a test harness that lowers, validates with exceptions off, and
  runs under wasmtime with exceptions off): XCC's longjmp test, all 6 groups OK. Not Asyncify: nothing runs on the
  host, the lowering is in the kernel, so programs built on ringzero get it.
- The bytes are untrusted and the lowering runs in ring 0, so the whole module is first validated by wasmparser
  (legacy exceptions on); every index taken from the module is checked as well. `tools/wasm/eh_bad.py` writes three
  malformed modules with a tag section (a call to a missing function in a try, `rethrow 5`, a cut code section): on
  ringzero each prints an `exceptions:` error, nothing runs, and the kernel goes on (the longjmp test and
  `check.lua` passed again in the same boot, SELFTEST PASS, state hash unchanged).
- Unsupported, refused with an `exceptions:` message: `delegate`, a `try` with a result type or more than one
  catch, other payload types, imported or exported tags, exnref.

wasmi's call depth limit was 1000 frames, too few for Lua's deep C calls (calls.lua, errors.lua, coroutine.lua
trapped with `call stack exhausted`); the kernel now sets 16384 (a frame is a few dozen bytes; the value stack
keeps its 1 MB cap).

### Lua 5.4.8 built on ringzero

`make lua-src` (`tools/lua.sh`) fetches Lua 5.4.8 and its test suite (sha256 pinned), patches them, and copies
to `/usr/src/lua` on the disk: `src` (the 34 files and headers), `rz` (libc additions), `tests` (the official
test files), `o` (objects), `check.lua`, `repl.txt`. It also writes `build/lua/cmds.txt`, the ringzero
commands: one `!run cc -Iusr/src/lua/rz -O2 -c -o usr/src/lua/o/X.o usr/src/lua/src/X.c` per file (33, luac.c
left out) plus `rz.c`, then one link with `--stack-size=1048576`. The shell has no scripts, so the list is typed by
`tools/boottest.py`. Relative paths keep the link line short (`.` is `/`); the program path itself must be
absolute.

What wcc needed changed in Lua (`tools/lua/lua-5.4.8-wcc.patch`, 287 lines of diff; the patched sources pass the
whole official suite natively, `all.lua`: `final OK !!!`):

| Issue | Where | Change |
|---|---|---|
| wcc compiles only a goto that jumps forward out of the statements before its label (`only escape goto supported`) | `ldo.c` `retry` (2) | the tail calls the comments already name (`return luaD_precall(...)`) |
| same | `lvm.c` `startfunc`, `returning`, `ret`, `l_tforcall`, `l_tforloop` | a loop around the interpreter with a state variable and one escape goto; the two TFOR gotos become fall-throughs (the cases are adjacent) |
| same | `lstrlib.c` `match` (`init`, `dflt`), `str_format` (`intcase`, an assertion in wcc) | `for (;;)` with `continue`; the default class decided before the switch; one case for the integer formats |
| wcc's printf has no `%a` | `luaconf.h` | `lua_number2strx` left undefined under `__XCC`: Lua's own hex float writer |

What XCC's libc lacks or gets wrong (`tools/lua/rz`, put first on the include path; `#include_next` for the
headers that exist):

| Gap | Fix |
|---|---|
| no `locale.h`, `sig_atomic_t`/`signal` | the C locale; `signal` does nothing (WASI has no signals) |
| no `BUFSIZ`, `freopen`, `setvbuf`, `ferror`, `clearerr`, `tmpnam` | added; `ferror` is always 0 (XCC's FILE has no error flag) |
| no `clock`, `struct tm`, `gmtime`, `localtime`, `mktime`, `strftime`, `difftime` | added, UTC only; `clock` is wall time since the first call |
| `system`, `abort` hidden on wasm | `system` reports no shell, `abort` exits 134 |
| `LLONG_MIN` is `-9223372036854775808LL`: the literal does not fit, becomes unsigned, `(double)LLONG_MIN` is positive | `(-LLONG_MAX - 1LL)`; it broke every float to integer conversion (`math.floor`, `//`, `tointeger`) |
| `pow` returns nan for a zero or negative base (`(-2)^3`, `0^0`) | `rz_pow` for those cases |
| the default C stack is 8 KiB | the link uses 1 MiB |
| `malloc` is K&R's: `free` walks the whole free list. Lua spent 99.6% of its time in it (node CPU profile; locals.lua took 63 s under node's JIT) | `malloc`, `free`, `realloc`, `calloc` replaced: power-of-two size classes, one free list each, O(1). locals.lua: 63 s -> 0.13 s |

Left as they are: `strtod` accepts `0x 2` (math.lua:480), printf cannot print `%.99f` of 1e308 (strings.lua:272),
reading a number right after a fixed-size read differs (files.lua:180, likely `ungetc`), `package.searchpath`
with a very long path (attrib.lua:33). `os.execute`, `io.popen` report no shell.

### Results (T185)

ringzero 2B q8 ISO, 8 vCPU KVM guest; SELFTEST PASS and `/prefill` state hash `0x59a85b34408e94fc` on every boot
(unchanged). XCC's suite replayed in full on the same build: 240 of 243 commands give the host's result, `return
void` and the longjmp test do better than on the host, and the file test's cwd check still fails: 202/203 tests. The longjmp test compiled on ringzero by cc.wasm:
`simple`, `zero`, `multiple_times`, `nested`, `volatile_local_preserved`, `sideeffect` all OK.

Lowering checked against a runtime with native exceptions: the 28 official Lua test files run under node 24 (which
has legacy exception handling) with the module as wcc wrote it and with the lowered module give the same exit
status and the same output for every file.

Lua built on ringzero (`!write /sys/module/ringzero/parameters/wasm_timeout 600`, then the 35 commands of
cmds.txt):

| | |
|---|---|
| build, all 34 compiles and the link | 840 s of run time (14 min) |
| slowest files | lgc.c 87 s, lvm.c 58 s, ldebug.c 58 s, lparser.c 53 s; with the default 60 s budget a first run lost ldo.c, ldump.c, lobject.c and lstate.c (times vary between runs by up to 3x for the same fuel) |
| link (`--stack-size=1048576`) | 3.7 s |
| `/usr/src/lua/lua.wasm` | 265 KB (285 KB after the lowering, in memory) |
| on the host, wasmtime | about 8 s for the same 35 commands: ringzero's interpreter is about 100x slower here |

Most of a compile is the preprocessor (lvm.c: 1.26 s of its 1.59 s under wasmtime; natively wcc takes 33 ms).

What runs (all `exit 0`): `lua -v` (`Lua 5.4.8  Copyright (C) 1994-2025 Lua.org, PUC-Rio`); `check.lua` (`check:
20 ok`: pcall/error with strings and tables, xpcall, nested pcall, runtime errors caught, coroutines, string.format,
gsub/match, table.sort, integer and float math, utf8, string.pack, os.date/os.time, io.open/write/lines/read,
append, os.remove, load); the REPL from a file (`-i < repl.txt`: `2 * 21` prints 42, an index error and an
`error()` are reported and the REPL goes on); the REPL typed at the console (an error, then the next line).

Official test suite (lua-5.4.8-tests, each file alone with `-e "_port=true _soft=true package.path=..."`, the
internal-API `T` tests skipped as in any build without ltests):

| | Pass |
|---|---:|
| ringzero | 24 / 28 |
| node 24 (native exceptions), same module | 25 / 28 (attrib.lua passes when its cwd is the tests directory) |
| the patched sources built natively with gcc | `all.lua` `final OK !!!` |

Failing on ringzero: strings.lua:272 (`%.99f` of 1e308, XCC's printf), math.lua:480 (`strtod` takes `0x 2`),
files.lua:180 (a number read right after a fixed-size read), attrib.lua:33 (`package.searchpath` over a very long
path; passes under node from the tests directory, so likely the cwd). Times on ringzero are short: calls.lua 4.1 s,
gc.lua 2.5 s, constructs.lua 1.9 s, everything else under 1.4 s.

## T189: a faster libc

`tools/xcc.sh` now applies `tools/xcc/libc.patch` to the pinned checkout (reset and cleaned first, so no object of
the old libc survives) before it builds; cc.wasm and every program it links get the patched libc. The malloc that
T185 put in Lua's `rz.c` moved there (size classes of 16, 24, 32, 48, ... bytes, O(1)), the stream buffers grew to
4 KiB, fgetc reads from the buffer, files are no longer flushed at every newline, and three of the libc bugs left
above are fixed (ungetc then fread, strtod on `0x 2` and on a hex `p` without digits, printf `%f` of 1e18 and
above). Measured on ringzero (same kernel, docs/research/WASM_SPEED.md, Stage 0 results):

| | before | after |
|---|---:|---:|
| hello.c | 604 ms | 54 ms |
| tests/valtest.c | 7.7 s | 0.48 s |
| Lua's lvm.c (`-O2`) | 40 to 88 s | 1.2 s |
| Lua 5.4.8, 34 compiles + link | 840 s | 17.1 s |
| XCC's suite on ringzero | 202/203 | 202/203 (the same file test check, the cwd) |
| Lua official test files | 24/28 | 24/28: strings.lua now stops at 273, math.lua at 606, files.lua at 248 (all later than before), attrib.lua at 33 |

On the host XCC's harness gives the same 201/203 verdicts with the patched libc as without it.
