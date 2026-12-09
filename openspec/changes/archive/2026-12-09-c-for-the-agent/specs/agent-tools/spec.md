## MODIFIED Requirements

### Requirement: Program tool budgets
run_code SHALL run MicroPython with a 5 s budget and run_wasm a /bin program, or a program cc made (an absolute .wasm path), with the wasm_timeout budget (default 60 s), both returning what the program printed; when run_wasm's path holds a whole command line, the words after the first SHALL be used as arguments, and a repeated program name at the start of args SHALL be dropped.
Source: kernel/src/upy.rs SHELL_MS, TOOL_MS, tool; kernel/src/wasm.rs SHELL_S, budget, tool

#### Scenario: Whole command in path
- **WHEN** the model calls run_wasm with path `seq 1 3`
- **THEN** /bin/seq runs with arguments 1 and 3
