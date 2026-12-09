## 1. Code
- [x] 1.1 wasm.rs: unlink of an open file deferred to the last close, `.` preopen as fd 4
- [x] 1.2 fs.rs: a write past the end fills from the end
- [x] 1.3 tools/xcc.sh and `make xcc`: XCC at a pinned commit, cc.wasm, headers, libc, license on the disk
## 2. Test
- [x] 2.1 Build and boot on the build box: SELFTEST PASS, /prefill state hash unchanged
- [x] 2.2 hello.c compiled and run on ringzero, absolute and relative paths
- [x] 2.3 XCC's wasm test suite: host (wasmtime) and ringzero pass counts, every difference explained
- [x] 2.4 Self-host: cc.wasm builds wcc on ringzero, the result compiles hello.c
## 3. Docs
- [x] 3.1 programs and build-options specs, INFO.md, README.md, CHANGELOG.md, docs/research/XCC.md
