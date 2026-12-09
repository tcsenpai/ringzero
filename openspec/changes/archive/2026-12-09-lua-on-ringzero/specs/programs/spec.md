## MODIFIED Requirements

### Requirement: WASI time budget in fuel slices
The system SHALL give a shell WASI run the seconds in /sys/module/ringzero/parameters/wasm_timeout (default 60, 1 to 86400) and an agent `run_wasm` run 10000 ms, SHALL check the deadline between fuel slices of 10,000,000, and SHALL stop a run past it with `stopped: time budget exceeded`.
Source: kernel/src/wasm.rs SHELL_S, PARAM, param_read, param_write, shell_cmd, SLICE, out, stop, run, status; kernel/src/sysfs.rs nodes, read; kernel/src/fs.rs write

#### Scenario: runaway loop from the agent
- **WHEN** a `run_wasm` program loops forever
- **THEN** it is stopped after about 10000 ms and the tool result ends with `[stopped: time budget exceeded]`

#### Scenario: REPL waits for the user
- **WHEN** a shell run blocks reading a typed line for 90 s
- **THEN** the run is not stopped by the budget, because time waiting for typed input is added to the deadline (kernel/src/wasm.rs:319-327)

#### Scenario: a longer shell budget
- **WHEN** the user types `!write /sys/module/ringzero/parameters/wasm_timeout 300` and then a `!run` that computes for 100 s
- **THEN** the run finishes and its status line shows `budget 300000 ms`

## ADDED Requirements

### Requirement: Legacy WebAssembly exceptions
The system SHALL run a module with legacy exception instructions (`try`, `catch`, `catch_all`, `throw`, `rethrow`) by lowering it to plain WebAssembly at load, SHALL trap when an exception leaves `_start`, SHALL load a module without a tag section unchanged, and SHALL refuse other forms (`delegate`, exnref, ...) with a message starting `exceptions:`.
Source: kernel/src/wasm_eh.rs lower (validates the module first); kernel/src/wasm.rs run; tools/wasm/eh_bad.py

#### Scenario: a malformed module with a tag section
- **WHEN** the user runs a module from tools/wasm/eh_bad.py (a call to a missing function inside a try)
- **THEN** the run prints `exceptions: invalid module: unknown function 99: ...`, nothing runs and the kernel keeps going

#### Scenario: setjmp and longjmp built by cc
- **WHEN** the user types `!run cc -o /tmp/lj.wasm /xcc/libsrc/tests/longjmp_test.c` and `!run /tmp/lj.wasm`
- **THEN** every test of the file passes and the run ends with `exit 0`

#### Scenario: errors caught in Lua built on ringzero
- **WHEN** Lua built by cc.wasm runs `print(pcall(error, "boom"))`
- **THEN** it prints `false	boom` and keeps running

### Requirement: Lua built on ringzero
The data disk prepared by `make lua-src` SHALL hold the Lua 5.4.8 sources patched for wcc in /usr/src/lua (src, rz with the libc additions, tests, an empty o), so that one `!run cc -c` per file and one link, the commands tools/lua.sh writes to cmds.txt, build /usr/src/lua/lua.wasm on ringzero.
Source: tools/lua.sh; tools/lua/lua-5.4.8-wcc.patch; tools/lua/rz; Makefile target lua-src

#### Scenario: the check script
- **WHEN** the user runs `!run /usr/src/lua/lua.wasm /usr/src/lua/check.lua` after the build
- **THEN** it prints `check: 20 ok` and the run ends with `exit 0`
