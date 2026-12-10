---
name: ringzero-wasi-app
description: Cross-compile a WASI program (C with wasi-sdk or XCC, Rust with wasm32-wasip1) on the build box and ship it prebuilt on ringzero's data disk in /bin, with its license; what the ringzero WASI runtime supports; drawing in a GraphicServer tab via /dev/gs/new; running and proving it in a scripted boot. Use when adding, porting or testing a program that runs under `!run` on ringzero.
---

# ringzero: build and ship a WASI app

Programs run in ring 0, WASI preview1, from the FAT32 data disk. `!run NAME` finds `/bin/NAME.wasm`. Two engines share
one WASI layer (`kernel/src/wasi.rs`): Wasmtime runs a program whose precompiled `.cwasm` the kernel pins by SHA-256
(the shipped apps, about 10x faster), wasmi (an interpreter) runs everything else (programs built on the OS by `cc`,
anything not pinned) and is the fallback. Build on the build box, never QEMU on the Mac. Examples: `examples/hello.c`,
`examples/hello-rs/` (next to this file), `tools/wasm/gsclock` (a GUI tab), `tools/wasm_apps.sh` (all shipped apps).
Below, `E=.agents/skills/ringzero-wasi-app/examples` and every command runs from the repo root.

## 1. Build

Toolchains come from the repo's own scripts (pinned, checksummed):

```sh
make wasm-apps        # tools/wasm_apps.sh: wasi-sdk 34 and Binaryen in build/wasm/dl, all /bin apps onto build/disk.img
make xcc              # tools/xcc.sh: XCC's native wcc in build/xcc/src/wcc (and cc.wasm for the OS)
rustup target add wasm32-wasip1
mkdir -p build/apps
```

C, wasi-sdk (full wasi-libc; the normal choice):

```sh
SDK=build/wasm/dl/wasi-sdk-34.0-x86_64-linux
$SDK/bin/clang --target=wasm32-wasip1 --sysroot=$SDK/share/wasi-sysroot -O2 -Wl,--strip-all -o build/apps/hello.wasm $E/hello.c
```

- Missing POSIX bits: add `-D_WASI_EMULATED_SIGNAL -D_WASI_EMULATED_PROCESS_CLOCKS -D_WASI_EMULATED_MMAN -D_WASI_EMULATED_GETPID`
  with the matching `-lwasi-emulated-*`; link `tools/wasm/c/nosys.c` for `system`, `tmpnam`, `tmpfile` (fail with ENOSYS).
- setjmp/longjmp (Lua, error recovery in interpreters): wasi-sdk has none that wasmi can run. Use Asyncify, exactly as
  the lua block of `tools/wasm_apps.sh`: compile with `-Itools/wasm/c` (its `setjmp.h` shadows libc's) and
  `-Dmain=rz_main` on the file with `main`, link `tools/wasm/c/rzsjlj.c`, give a big stack
  (`-Wl,-z,stack-size=4194304`), then `wasm-opt --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals --asyncify -O2 --strip-debug IN -o OUT`
  (Binaryen in `build/wasm/dl/binaryen-version_133/bin`). `--asyncify` must come before `-O2`. No setjmp: skip all this.

C, XCC on the host (small libc, fewer headers; the same compiler the OS ships as `cc`):

```sh
build/xcc/src/wcc -o build/apps/hello-xcc.wasm $E/hello.c
```

XCC's setjmp/longjmp uses legacy wasm exceptions; the kernel lowers them at load (`kernel/src/wasm_eh.rs`), so no
Asyncify step. If a header is missing, the program needs wasi-sdk.

Rust:

```sh
cargo build --release --target wasm32-wasip1 --manifest-path $E/hello-rs/Cargo.toml --target-dir build/apps/target
cp build/apps/target/wasm32-wasip1/release/hello-rs.wasm build/apps/
```

Use `[profile.release] opt-level = "s"`, `strip = true`. Crates with C parts (mimalloc, ring) usually fail: turn those features off.

## 2. What the runtime gives

- Preopens: `/` (fd 3) and `.` (fd 4, the same dir). No cwd change (`PWD=/`, chdir is not a WASI call); relative paths start at `/`. `..` above `/` is refused.
- env: `HOME=/ PWD=/ PATH=/bin TERM=dumb`. Args as typed: `!run NAME a "b c" < FILE` (stdin from FILE).
- Clocks: realtime (RTC), monotonic; `poll_oneoff` sleeps; `random_get` (RDRAND).
- Read-only: `/var/lib/ringzero` (EACCES), `/proc`, `/sys`, `/etc` virtual files (EROFS; a few `/sys` params are writable). `/tmp` is writable.
- `/dev/tcp/HOST/PORT`, `/dev/tls/HOST/PORT` are read-write streams. No sockets API, no fork/exec, no threads, no signals, no dlopen: ENOSYS (logged once per run in the kernel log).
- Shell budget: 60 s, `!write /sys/module/ringzero/parameters/wasm_timeout 600` (1 to 86400). The agent's `run_wasm` has the same budget (since T187), output cut to about 1500 tokens. Ctrl-C stops a run.
- Memory: 256 MiB linear memory cap. wasmi: 48 MB max module size, 16384 wasm frames. Wasmtime: a .cwasm up to the
  192 MiB code region (RINGZERO_CODE_MIB), 512 KiB of native stack (deeper recursion traps: call stack exhausted).
- A shell run has a terminal: stdin is typed lines, `/dev/tty` raw keys, isatty() true.

GraphicServer tab (GUI on: kernel command line `gui`, or `!write /sys/module/ringzero/parameters/gui Y`):

1. Read `/dev/gs/new`: `size: COLS x ROWS cells, W x H pixels (cell CW x LH)`, or `size: none` (GUI off: skip drawing).
2. Open it read-write: a new center tab named after the program, focused (at most 6). The tab goes when the file closes or the program ends.
3. Write the panel command stream: `text COL ROW RRGGBB STRING`, `bold ...`, `rect SLOT X Y W H RRGGBB`, `bar ...`, `spark ...`, `line ...`, `del`, `clear [ROW]` (`cat /dev/gs/left` prints the format). At most 16 KiB and 512 commands per write.
4. Read events: `key NAME` / `click COL ROW`, one per line; a read waits up to 1 s, 0 bytes means none. Ctrl-Q stops the program.

See `$E/hello-rs/src/main.rs` (minimal) and `tools/wasm/gsclock/src/main.rs` (event loop).

## 3. Ship it

Apps live on the data disk, not in the ISO (the ISO holds only the kernel and the model modules).

- Try it: `mcopy -o -i build/disk.img build/apps/hello.wasm ::/bin/` (no guest may have the image open).
- Ship it for good: add a block to `tools/wasm_apps.sh` that writes `$OUT/NAME.wasm` (pin versions and SHA-256 with
  `fetch URL SHA`, follow the existing blocks), and `$OUT/licenses/NAME/LICENSE` for third-party code. `make wasm-apps`
  copies `build/wasm/*.wasm` to `/bin` and `build/wasm/licenses/*` to `/usr/share/licenses/`. A separate tree with
  headers or libs (like XCC) gets its own script and make target (`make xcc`).
- Never commit .wasm or .cwasm files or downloads; commit the source or the build step.
- Docs: a new /bin program is user-visible: follow the `ringzero-surfaces` skill (INFO /bin list, MANUAL, CHANGELOG, specs).

### Ship it on Wasmtime (.cwasm)

A shipped app runs on Wasmtime only when the ISO and the disk agree on it:

1. `make wasm-apps` (or `make xcc`) ends with `make cwasm`: `tools/cwasm.sh` compiles every `build/wasm/*.wasm` and
   `build/xcc/root/bin/cc.wasm` with `tools/wtc` (Wasmtime 44, Cranelift on the host, target `x86_64-unknown-none`,
   the settings of `kernel/src/wt_config.rs`) into `build/cwasm/NAME.cwasm`, writes `build/cwasm/manifest.txt`
   (`NAME WASM_SHA256 CWASM_SHA256`) and copies the .cwasm files to `/var/lib/ringzero/cwasm/` on the disk.
   A test program outside `build/wasm`: `make cwasm CWASM_EXTRA=build/apps/hello.wasm`, then copy
   `build/cwasm/hello.cwasm` to `::/var/lib/ringzero/cwasm/` with mtools.
2. Then `make iso`: the kernel build embeds the manifest (`RINGZERO_CWASM`). An ISO built before the apps pins
   nothing, and every program runs on wasmi.
3. At a run the kernel hashes the .wasm, finds its line, reads `/var/lib/ringzero/cwasm/NAME.cwasm` into its code
   region and checks its SHA-256: a mismatch is refused (`wt: ... is not the pinned ...` in the log) and the program
   runs on wasmi. `wt: ... loaded for ...` in the log shows the load; the status line ends with `wasmtime` instead
   of `N M fuel`.
4. `!write /sys/module/ringzero/parameters/wasm_engine wasmi` runs everything on wasmi (A/B, or a suspected Wasmtime
   problem); `wasmtime` switches back.

A changed .wasm needs a new .cwasm and a new ISO. `make iso WASMTIME=0` builds a kernel without Wasmtime. Modules
with legacy exceptions (XCC's setjmp/longjmp) are lowered by `tools/wtc` with the kernel's own pass first.

## 4. Run and prove

One QEMU on the build box at a time (`pgrep -af qemu-system`, `free -m` first); never kill one you did not start.

```sh
make iso
cd tools && DISK=../build/disk.img python3 boottest.py ../build/ringzero.iso bios ../build/bt 8 \
  '/prefill 32' '!run hello a b' '!run hello-rs x y' \
  '!write /sys/module/ringzero/parameters/gui Y' '!run hello-rs gui' 'SLEEP 1.5' 'SHOT gs' 'WAIT 3'
grep -n "SELFTEST\|STATE pos\|\[wasm\]\|hello" ../build/bt/timed.log
```

Proof that it ran: the program's output lines, then `[wasm] exit N in ... ms` with the expected exit status (`trap:`
or `stopped:` is a failure), ending in `wasmtime` for a pinned .cwasm or `N M fuel` on wasmi. `build/bt/gs.png` shows the tab. The boot must still print `SELFTEST PASS`; if the
kernel changed, the `/prefill 32` line `STATE pos ... fnv ... logits fnv ...` must equal main's on the same model.
