## Why
T53: a C compiler on ringzero, so programs can be built on the system itself. XCC's wcc (MIT) is a preprocessor,
C compiler and linker in one program that writes WASI modules, and it builds itself as a WASI program (cc.wasm),
so it needs nothing from the runtime but files. Run on ringzero it trapped on every compile: its `tmpfile()`
unlinks the file and keeps the fd, and ringzero deleted the data. Relative paths failed too: XCC's libc only
resolves them through a preopen named `.`.

## What Changes
- A file unlinked while a program has it open keeps its data for the open fds and is deleted at the last close or
  at the end of the run; the name is gone at once for the program's lookups (POSIX).
- fd 4 is a second preopened directory, `.`, the working directory, which is `/` (the same as `PWD=/`).
- A write past the end of a file writes its zeros from the end.
- `make xcc` builds XCC at a pinned commit (tools/xcc.sh) and copies `/bin/cc.wasm`, `/usr/include`,
  `/usr/lib/wcrt0.a`, `/usr/lib/wlibc.a` and `/usr/share/licenses/xcc/LICENSE` onto the data disk.
- tools/xcc_tests.py runs XCC's wasm test suite under wasmtime and replays it on ringzero; boottest.py takes
  TIMEOUT.

## Impact
- kernel/src/wasm.rs (unlinked, is_open, gone, close, closed, PREOPENS, path_op, path_open, fd_close,
  fd_renumber, run), kernel/src/fs.rs (write_file_at), Makefile (xcc), tools/xcc.sh, tools/xcc_tests.py,
  tools/boottest.py.
- Specs: programs, build-options. Docs: INFO.md, README.md, CHANGELOG.md, docs/research/XCC.md.
