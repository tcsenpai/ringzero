## 1. Code
- [x] 1.1 wasm_eh.rs: legacy exceptions lowered at load time, wired into wasm.rs run
- [x] 1.2 wasm_timeout module parameter for the shell budget
- [x] 1.3 tools/lua.sh, the wcc patch, tools/lua/rz and `make lua-src`
## 2. Test
- [x] 2.1 Build and boot on the build box: SELFTEST PASS, /prefill state hash unchanged
- [x] 2.2 XCC's longjmp test on ringzero
- [x] 2.3 Lua built on ringzero: -v, a script, the REPL, pcall/error, io on files; official test files
## 3. Docs
- [x] 3.1 programs and build-options specs, INFO.md, README.md, CHANGELOG.md, docs/research/XCC.md
