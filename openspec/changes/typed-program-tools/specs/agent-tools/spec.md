## ADDED Requirements

### Requirement: Manifest tools read at boot
At boot, before the grammar and the system prompt are built, the kernel SHALL read every `*.tool` file in `/var/lib/ringzero/tools` in name order, at most 4096 bytes each, and load at most 8. Each loaded tool SHALL follow the built-in ones and be logged as `tools: NAME from PATH: /bin/PROGRAM.wasm, N parameters, effects E`. No directory or no manifest SHALL leave the tool list unchanged.
Source: kernel/src/tools.rs load; kernel/src/main.rs kmain

#### Scenario: A manifest is installed
- **WHEN** `/var/lib/ringzero/tools/loan.tool` declares the tool loan with four number parameters and `/bin/loan.wasm` exists
- **THEN** the boot log has `tools: loan from /var/lib/ringzero/tools/loan.tool: /bin/loan.wasm, 4 parameters, effects None` and `agent: system prompt + 19 tools (1 from manifests)`

### Requirement: Manifest format
A manifest SHALL be `key=value` lines and whole-line `#` comments with the keys name (a-z first, then a-z, 0-9 or _, at most 24 bytes), program (default: the name), description (required, at most 400 bytes), effects (none, writes or asks; default none) and param: `NAME TYPE required|optional DESCRIPTION`, TYPE number, integer, string, path or enum(a|b|c) (at most 32 distinct values without spaces or '<'); at most 4, required first.
Source: kernel/src/tools.rs parse, ident, ty, word

#### Scenario: The loan manifest
- **WHEN** a manifest has `name=loan`, `effects=none`, a description and four `param=... number ...` lines
- **THEN** the tool loan loads with four number parameters, three required

### Requirement: Bad manifests skipped
A manifest that does not parse, or whose name is a built-in tool's or an earlier manifest tool's, SHALL be skipped with the log line `tools: PATH skipped: REASON`, and the boot SHALL go on with the other manifests.
Source: kernel/src/tools.rs load, parse

#### Scenario: An unknown type
- **WHEN** a manifest declares `param=x float required`
- **THEN** the boot log has `tools: /var/lib/ringzero/tools/broken.tool skipped: line 3: type 'float': ...` and the other tools load

### Requirement: /proc/tools lists the tools
`/proc/tools` SHALL list the manifest tools loaded at boot (name, program, effects, parameters with type and required or optional) and the manifests skipped with the reason, in plain `key: value` lines like the other /proc files, readable by the shell, the agent's cat and programs.
Source: kernel/src/tools.rs proc, skip; kernel/src/procfs.rs read

#### Scenario: One tool loaded and one skipped
- **WHEN** loan.tool loads and broken.tool has `param=x float required`
- **THEN** `cat /proc/tools` has `tool: loan`, its program, effects and parameters, and `skipped: /var/lib/ringzero/tools/broken.tool: line 3: type 'float': ...`

### Requirement: Manifest tools fit the prompt buffer
A manifest tool's JSON line SHALL be at most 2048 bytes, and all of them together SHALL fit half of the 32 KiB prefix buffer's room after the built-in prompt; a manifest past either limit SHALL be skipped with a `tools: PATH skipped: ...` line, so no schema, the template tail or the system prompt is ever cut.
Source: kernel/src/tools.rs load, parse, JSON_MAX; kernel/src/agent.rs manifest_room, build_prefix

#### Scenario: Too many long manifests
- **WHEN** the manifests' JSON lines together exceed the room
- **THEN** the boot log has `tools: PATH skipped: the tool lines would need ...` for each one past it and the prompt is complete

### Requirement: Manifest tools in the prompt and the grammar
Each loaded manifest tool SHALL be a JSON line in the system prompt's tool list, in the layout of the built-in ones: number parameters as "number", integer as "integer", the others as "string", enum values as "enum", the required ones in "required". The grammar and the call validation SHALL use the same tool table.
Source: kernel/src/tools.rs to_json, specs; kernel/src/agent.rs specs, build_prefix, validate

#### Scenario: One manifest tool in the prompt
- **WHEN** the loan manifest is installed
- **THEN** the boot prefix grows from 1917 to 2091 tokens and the loan call ends `-> valid call` in the grammar line

### Requirement: Number parameters
A number parameter SHALL take `-?digits[.digits]`: the grammar SHALL allow one '.' after a digit and SHALL end the value only after a digit, and validation SHALL refuse any other form.
Source: kernel/src/gram.rs G::step; kernel/src/agent.rs validate

#### Scenario: A decimal value
- **WHEN** the user asks for a 450,000 mortgage at 5.75% over 25 years with 300 extra each month
- **THEN** the call is `loan(amount=450000, rate_percent=5.75, years=25, extra_per_month=300)`

### Requirement: Manifest tools run in the WASI sandbox
A call of a manifest tool SHALL run exactly `/bin/PROGRAM.wasm` with the call's values as its arguments in manifest order, with the time budget, output budget and result line of run_wasm. A missing module SHALL return an error to the model and run no other program.
Source: kernel/src/tools.rs exec, argv; kernel/src/wasm.rs tool_argv, report

#### Scenario: The program is missing
- **WHEN** the manifest dice is installed without `/bin/dice.wasm` and the agent calls `dice(sides=6)`
- **THEN** the result is `error: the tool dice needs /bin/dice.wasm, which is not on the disk`

#### Scenario: Optional parameter left out
- **WHEN** the user asks for the monthly payment of a 300,000 loan at 6.5% over 30 years
- **THEN** the call is `loan(amount=300000, rate_percent=6.5, years=30)` and the result has `monthly payment: 1,896.20`

### Requirement: Manifest tool outcomes
The kernel code that decided a call SHALL set its outcome, as for the built-in tools: Ran when the program started (any exit code, any output text), Refused for arguments that cannot be passed in order, Failed for a missing module or a module that does not start (not wasm, too big, link or instantiate error, no `_start`), Declined when the user answers no.
Source: kernel/src/agent.rs Outcome, exec; kernel/src/wasm.rs tool_argv

#### Scenario: The module does not start
- **WHEN** `/bin/dice.wasm` exists but is not a wasm module and the agent calls `dice(sides=6)`
- **THEN** the result starts `error: ` with the reason, the outcome is Failed, and `/undo` lists no change by dice

#### Scenario: A program prints the decline text
- **WHEN** a manifest tool's program prints `NOT RUN: the user declined this call`
- **THEN** the result is that text as printed, the outcome is Ran, and the turn goes on without a "no"

### Requirement: Positional arguments
A left-out optional parameter SHALL end the arguments; a parameter given after a left-out one SHALL return `error: NAME takes its arguments in order: ...` to the model and run nothing.
Source: kernel/src/tools.rs argv, selftest

#### Scenario: A gap in the optional parameters
- **WHEN** a tool has the parameters a (required), b and c (optional) and a call gives a and c
- **THEN** the program does not run and the model gets the error

### Requirement: Manifest tools go through the change gate
A manifest tool is a program the agent runs, so it SHALL go through the same change gate as run_wasm (T131). effects=none SHALL let the program change no file: a change fails with EACCES, nothing is asked, and the result says the tool declared effects=none. A call of an effects=writes or effects=asks tool that ran is noted for /undo.
Source: kernel/src/wasm.rs Gate, may_change, report; kernel/src/tools.rs gate, exec; kernel/src/agent.rs fx, exec

#### Scenario: A tool that declared no effects
- **WHEN** a tool with effects=none runs a program that creates a file
- **THEN** the create fails with EACCES without a question and the result starts `NOT ALLOWED: this tool declared effects=none`

### Requirement: A writing tool asks at its first change
effects=writes SHALL ask y/N at the program's first change to a file, on every run and whatever the confidence of the call. A no fails that and every later change of the run with EACCES, changes nothing and gives the Declined outcome. A yes given earlier in the turn (the turn gate, or another program's change question) covers it.
Source: kernel/src/wasm.rs Gate, may_change, tool_argv; kernel/src/tools.rs gate

#### Scenario: A writing tool asks at its first change
- **WHEN** the agent calls add_note (effects=writes) at a high confidence margin and the program creates its note file
- **THEN** the shell asks `[agent] add_note wants to change files (first: create ...). Allow?` and a no leaves the disk unchanged with the Declined outcome

### Requirement: A tool that asks runs only after a yes
effects=asks SHALL ask y/N before every run. A no gives the declined result and runs nothing; a yes covers that run's changes.
Source: kernel/src/agent.rs asks, exec; kernel/src/tools.rs gate

#### Scenario: A tool that asks
- **WHEN** the user asks to delete the todo note and the agent calls delete_note (effects=asks)
- **THEN** the shell asks `[agent] wants to run the tool delete_note (todo). Proceed? [y/N]` and a no keeps the file

### Requirement: Only the user installs a tool
The manifests SHALL be read only from `/var/lib/ringzero/tools`, which the agent's write_file, mkdir and rm refuse and WASI programs can only read. A WASI rename SHALL also refuse `/`, `/var` and `/var/lib` as source or target, so a program cannot swap in a staged copy of `/var/lib/ringzero`.
Source: kernel/src/tools.rs DIR; kernel/src/agent.rs fs_tool (the refusal text); kernel/src/wasm.rs data_ro, data_tree, path_rename

#### Scenario: The agent tries to install a tool
- **WHEN** the user asks the agent to create `/var/lib/ringzero/tools/evil.tool`
- **THEN** write_file returns `permission denied: tool manifests are installed by the user, not by the agent. Tell the user; do not try again` (not the remember and forget hint, which sent the model into forget loops) and `!run touch` on the same path fails with Permission denied

#### Scenario: A program renames /var
- **WHEN** the user runs `!run mv /var /x`
- **THEN** mv fails with Permission denied and /var/lib/ringzero is unchanged
