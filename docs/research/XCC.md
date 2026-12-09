# XCC: a C compiler on ringzero (T53, T183, T184)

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
| WebAssembly exception handling (legacy `try`/`throw`) | XCC compiles `setjmp`/`longjmp` to legacy exception instructions; wasmi 2.0.3 rejects such a module (`exceptions proposal not enabled`). XCC's longjmp test cannot run on ringzero | wasmi has no exception handling; wasmtime 39 cannot run it either (it has only the new proposal) |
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

## For the Lua step (T185)

- Lua's errors are `setjmp`/`longjmp` (`LUAI_THROW`). wcc turns them into legacy exception instructions, which
  wasmi 2.0.3 cannot load: a Lua built by cc.wasm will not run on ringzero as it is. Options: exception handling
  in the runtime (a wasmi change), a Lua build whose `LUAI_THROW`/`LUAI_TRY` avoid setjmp (errors would end the
  program), or an Asyncify-style transform like the one `tools/wasm/c` uses for wasi-sdk's Lua (Binaryen runs on
  the host, not on ringzero).
- XCC's libc is small: check `libsrc` for what Lua's `liolib`, `loslib` (`system`, `tmpnam`, `clock`, `locale`)
  and `lmathlib` call before building; missing functions fail at link time.
- No `make` on ringzero: one `!run cc` per file (`-c -o /path/x.o`), then a link line with every object. Lua's
  about 35 files: expect a few minutes (wcc's own 27 files took 133 s).
- Use absolute paths, or paths relative to `/`: `.` is `/`.
- Speed: expect about 60x the host's wasmtime time per compile.
