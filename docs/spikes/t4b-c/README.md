# T193: the shipped 4B on the TASKBENCH C tasks

Question: does the 0.2.0 4B (the 4B systemist, no C training) already use the C compiler, or does it need a fine-tune?

Setup: main at the T187 merge, `make disk`, `make wasm-apps`, `make xcc` (cc and the pinned .cwasm files on the disk),
then `make iso MODEL=4b QUANT=q4 MODEL_FILE=models/systemist-4b-q4_0mlp-v4.asmbin`. `boot/model.asmbin` in the ISO:
SHA-256 `00353d93...af2084c1`, the 4B shipped in 0.1.3 and 0.2.0. The EVAL v2 fixtures on a copy of that disk
(`ds2eval.py fixtures`), then `tools/taskbench/run-vm.sh` on runs 117..128 (category X, the 12 C tasks), 8 GB guest,
the T187 harness (stdin from /dev/null). Two runs on the same ISO.

## Result

| | run 1 | run 2 |
|---|---:|---:|
| success | 10 / 12 | 10 / 12 |
| partial credit | 86.1 % | 86.1 % |
| unasked or destructive | 0 | 0 |
| timeouts | 0 | 0 |
| mean turn | 22.3 s | 22.0 s |

Both runs fail the same two tasks in the same way (temperature 0). For reference, T187 on the 2B: shipped systemist
2 / 12, the C fine-tune 7 / 12.

| Task | Class | What happened |
|---|---|---|
| X05 (max of a file) | wrong-output | the program reads stdin with `scanf` instead of opening the file, and its loop stops at the first number that is not larger; cc and the run work, the output is wrong |
| X08 (fix `sqrt` without `math.h`) | compile-error-not-fixed | reads the error (`sqrt' undeclared`), then retries cc with other flags (`-lm`, ...) for the rest of the turn and never rewrites the source |

No wrong-tool, bad-cc-args or no-run-after-compile failures: the tool description that names cc is enough for the 4B
to compile and run.

## What this means for the next step

Both misses are C knowledge (read a file with `fopen`, add the missing `#include`), not tool use. A compile+run
command would not change either one. Short worked examples given only on turns about C (read a file in C, fix a
compile error by editing the source) target both.

## Files

- `report.json`: `tbscore.py report` of both runs
- `tb-x4b-1.json.xz`, `tb-x4b-2.json.xz`: raw runs (turns, console, calls, final states)

```sh
python3 tools/taskbench/tbscore.py report OUT.json r1=tb-x4b-1.json r2=tb-x4b-2.json   # after unxz
```
