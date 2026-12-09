## Why
T185: Lua 5.4 as the first real program built on ringzero by cc.wasm (XCC's wcc). Lua's errors are
setjmp/longjmp, which wcc compiles to the legacy WebAssembly exception instructions; wasmi has no exception
handling (2.0.5 and its main branch, tracking issue wasmi-labs/wasmi#1137) and refused such modules, so pcall
could not work and XCC's longjmp test could not run. A Lua file also takes more than the shell's 60 s to compile
on the interpreter (lvm.c), and Lua needs a few things XCC's libc lacks.

## What Changes
- The kernel lowers a module with legacy exceptions to plain WebAssembly when it loads it (kernel/src/wasm_eh.rs),
  instead of forking wasmi; modules without a tag section load unchanged.
- /sys/module/ringzero/parameters/wasm_timeout: the shell's WASI time budget in seconds (default 60).
- `make lua-src` (tools/lua.sh): Lua 5.4.8 and its test suite at a pinned sha256, a patch for wcc's goto limits
  and missing `%a`, libc additions (tools/lua/rz), a check script, onto /usr/src/lua; the build commands for
  ringzero in cmds.txt.

## Impact
- kernel/src/wasm_eh.rs (new), kernel/src/wasm.rs, kernel/src/sysfs.rs, kernel/src/fs.rs, kernel/src/main.rs,
  kernel/Cargo.toml (wasmparser, already a dependency of wasmi), Makefile (lua-src), tools/lua.sh, tools/lua/.
- Specs: programs, build-options. Docs: INFO.md, README.md, CHANGELOG.md, docs/research/XCC.md.
