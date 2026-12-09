## 1. Code
- [x] 1.1 tools/xcc/libc.patch applied by tools/xcc.sh on a clean tree
- [x] 1.2 tools/lua/rz/rz.c without its allocator
## 2. Test
- [x] 2.1 XCC's suite on the host with the patched libc: same 201/203 verdicts as before
- [x] 2.2 On ringzero: XCC's suite, Lua build, check.lua and official tests, gsclock, SELFTEST PASS, /prefill state hash unchanged
- [x] 2.3 The daily-driving benchmark before and after
## 3. Docs
- [x] 3.1 specs, INFO.md, CHANGELOG.md, docs/research/XCC.md, docs/research/WASM_SPEED.md
