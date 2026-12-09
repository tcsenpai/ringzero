## Why
T187: cc.wasm runs on ringzero (T184), but the system agent did not know it: asked to compile C it called run_code
(MicroPython) with the C source, or ran the compiled program with python3. Its run_wasm budget was a fixed 10 s, so a
compile that the user had given more time with wasm_timeout still stopped at 10 s, and a stopped run said only
`stopped: time budget exceeded`, without the limit or where it is set.

## What Changes
- run_wasm's description names cc and the programs it makes (`cc -o /a.wasm /a.c, then /a.wasm`): the boot prefix
  changes, so the /prefill state hash changes.
- The agent's run_wasm uses /sys/module/ringzero/parameters/wasm_timeout like the shell (default 60 s, was 10 s);
  a stopped run's tool result names the budget and the file.
- The manual gains a "Compiling C" section (baked vectors rebuilt by the normal two-pass build).
- TASKBENCH gains category X (12 C tasks); tools/trainv3/ccgen.py writes training records for these routines.

## Impact
- kernel/src/agent.rs (TOOLS), kernel/src/wasm.rs (budget, tool), docs/MANUAL.md.
- tools/taskbench (tasks, tbrun, tbscore, test_tasks), tools/toolds2/validate.py, tools/trainv3/ccgen.py.
- Specs: programs, agent-tools. Docs: INFO.md, ARCHITECTURE.md, DEMOS.md, CHANGELOG.md, docs/research/XCC.md.
