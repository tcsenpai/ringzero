## Why
A WASI program in `/bin` reaches the model only through `run_wasm(path, args)`: one free-text command line the model
must write and quote correctly, which the grammar cannot check, and which the model finds only if the system prompt
or a file in the memory index names the program. The built-in tools have the opposite trade-off: typed parameters
the grammar holds every call to (0 malformed calls), but each one is Rust in the kernel, so adding one means a
rebuild, and it runs with the kernel's full power.

A typed tool that runs a sandboxed program gets both: the model calls `loan(amount=450000, rate_percent=5.75,
years=25)` against a schema, and the code still runs in the WASI sandbox with its fuel, time and memory limits. It
also moves a step toward the roadmap item "Tools as capabilities in ring 3".

## What Changes
- A manifest `/var/lib/ringzero/tools/NAME.tool` (key=value lines like `/var/lib/ringzero/settings`) declares a tool:
  name, program (`/bin/PROGRAM.wasm`), description, at most 4 typed parameters in argument order (number, integer,
  string, path, enum(a|b|c)), and effects (none, writes, asks).
- At boot, before the grammar and the system prompt are built, the kernel reads the manifests (at most 8, sorted by
  file name). Each one that parses adds a JSON line after the built-in tools and a spec to the tool table; one that
  does not is skipped with a `tools: ... skipped: REASON` log line. No directory or no manifest: nothing changes.
- A call of a manifest tool runs the program in the WASI sandbox with the values as argv in manifest order, with the
  same output budget and result line as run_wasm. An optional parameter left out ends the arguments; a later one
  given after a gap is an error for the model.
- New parameter type `number` (Ty::Num): the grammar takes `-?digits[.digits]` (Ty::Int plus one '.' after a digit).
- Effects say what the program may change, through the T131 change gate of programs the agent runs (issue #4): none
  fails any change with EACCES, writes asks y/N at the first change of every run (a yes earlier in the turn covers
  it), asks asks y/N before every run and its yes covers the run's changes. A module that does not start is Failed.
- `/proc/tools` lists the loaded tools and the skipped manifests with the reason.
- A specific refusal for `/var/lib/ringzero/tools`: tool manifests are installed by the user, not by the agent.
- Only the user installs a tool: `/var/lib/ringzero` is out of reach of the agent's file tools and read-only for
  programs, so neither the model nor a program can add a tool or change its description.

## Impact
- kernel/src/tools.rs (new); kernel/src/agent.rs (BUILTIN_SPECS, specs(), Ty::Num, prompt, validate, dispatch, effect
  lists); kernel/src/gram.rs (specs(), Ty::Num); kernel/src/wasm.rs (tool_argv, report); kernel/src/main.rs (boot).
- The boot prefix grows by each manifest's JSON line (the loan tool: 174 tokens); a changed tool set misses the boot
  cache and the hibernation key once, as any prefix change does.
- 8 tools are 1 to 1.5k tokens (about 130 per short manifest, 190 per long one) and a few seconds at boot on a cache
  miss. More than 14 manifest tools need gram::open's u32 mask widened.
- Specs: agent-tools. Docs: INFO.md, MANUAL.md (three sections), README.md, ARCHITECTURE.md (diagram). Not yet: the site.
