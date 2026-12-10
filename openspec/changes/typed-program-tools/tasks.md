## 1. Code
- [x] 1.1 tools.rs: manifest parser (key=value, typed params, effects), JSON line, load at boot, exec, selftest
- [x] 1.2 agent.rs: BUILTIN_SPECS + specs(), Ty::Num, manifest JSON lines in the prefix, validate, dispatch, fx/asks/ask_low
- [x] 1.3 gram.rs: specs(), Ty::Num as Int with one '.'; wasm.rs: tool_argv, shared report
## 2. Test
- [x] 2.1 In-OS (4B q4, 16 vCPU KVM): selftests PASS, broken manifest skipped, loan loaded (19 tools, 2091 tokens)
- [x] 2.2 Calls: decimal rate with all four parameters, optional parameter left out, "12k at zero interest", cpuinfo unchanged
- [x] 2.3 effects=writes (add_note: runs at high confidence, /undo notes it, asks under CONF_ASK=100), effects=asks
      (delete_note: asks at margin 1.00, no keeps the file, y deletes it), the argv gap rule (selftest),
      write_file and a program's touch into /var/lib/ringzero/tools refused
- [ ] 2.4 tooleval and sealed-test runs with a manifest installed (does an extra tool change the built-in calls?)
## 2b. Review (CodeRabbit on PR #1)
- [x] exact /bin/PROGRAM.wasm and a missing-module error; JSON line and total prompt budget; number form;
      enum characters, at most 32 values, no duplicates; /undo list from the outcome; INFO example comments
- [x] WASI rename refuses /, /var and /var/lib (staged-copy swap of /var/lib/ringzero)
- [x] manifest tools return the T130 outcome from tools::exec (issue #2); no output-text check, no "(program output) " prefix
## 3. Docs
- [x] 3.1 agent-tools delta spec, INFO.md programs section
- [x] 3.2 MANUAL.md, README.md, ARCHITECTURE.md
- [ ] 3.3 site
## 4. Maintainer review (PR #1, 2026-12-02)
- [x] 4.1 /proc/tools: loaded tools and skipped manifests with the reason
- [x] 4.2 docs: MANUAL.md, README.md, ARCHITECTURE.md diagram
- [x] 4.3 a specific refusal for /var/lib/ringzero/tools
- [x] 4.4 effects through the T131 gate (none: EACCES, writes: first change, asks: before the run); docs notes on overlap and asks
- [x] 4.5 prompt cost next to MAX_TOOLS; the u32 mask limit at 14 manifest tools
- [x] 4.6 a module that does not start is Failed, not Ran (CodeRabbit)
