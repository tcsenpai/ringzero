## MODIFIED Requirements

### Requirement: WASI time budget in fuel slices
The system SHALL give a shell or agent WASI run the seconds in /sys/module/ringzero/parameters/wasm_timeout (default 60, 1 to 86400), SHALL check the deadline between fuel slices of 10,000,000, and SHALL stop a run past it with `stopped: time budget exceeded` (the agent's result adds the budget and the file).
Source: kernel/src/wasm.rs SHELL_S, PARAM, param_read, param_write, budget, shell_cmd, tool, SLICE, out, stop, run, status; kernel/src/sysfs.rs nodes, read; kernel/src/fs.rs write

#### Scenario: runaway loop from the agent
- **WHEN** a `run_wasm` program loops forever
- **THEN** it is stopped after about 60 s (wasm_timeout) and the tool result ends with `[stopped: time budget exceeded (60 s, set in /sys/module/ringzero/parameters/wasm_timeout)]`

#### Scenario: REPL waits for the user
- **WHEN** a shell run blocks reading a typed line for 90 s
- **THEN** the run is not stopped by the budget, because time waiting for typed input is added to the deadline (kernel/src/wasm.rs:319-327)

#### Scenario: a bad budget value
- **WHEN** the user types `!write /sys/module/ringzero/parameters/wasm_timeout 0`
- **THEN** the write fails with `invalid argument: wasm_timeout takes seconds, 1 to 86400`

#### Scenario: a longer shell budget
- **WHEN** the user types `!write /sys/module/ringzero/parameters/wasm_timeout 300` and then a `!run` that computes for 100 s
- **THEN** the run finishes and its status line shows `budget 300000 ms`
