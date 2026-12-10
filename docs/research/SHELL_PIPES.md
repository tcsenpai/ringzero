# T195: pipes, redirects and lists in the shell

The `!run` line and the agent's `run_wasm` args are parsed as a POSIX sh list (`kernel/src/wasm.rs` `parse`, run by
`exec`). Before T195 the only operator was `< FILE`; `|` and `>` were passed to the program as arguments (T194 found
`ls / | sort` listing a file named `|`).

## What works

| Syntax | Behaviour |
|---|---|
| `a \| b \| c` | the programs run one after another; each one's stdout is the next one's stdin |
| `< FILE`, `> FILE`, `>> FILE` | stdin from a file; stdout truncates or creates, or appends |
| `2> FILE`, `2>> FILE`, `2>&1` | stderr to a file, or with stdout (also into a pipe) |
| `a ; b`, `a && b`, `a \|\| b` | always, on success, on failure; a pipeline's status is its last program's |
| `"..."`, `'...'`, `\;` `\|` `\>` | quotes keep spaces and operators; a backslash escapes an operator (`find -exec ... \;`) |

Not supported: globs, variables, `$(...)`, background `&` (a single `&` stays an ordinary character, as before),
fd duplications other than `2>&1`. Redirect targets are files on the disk and `/dev/null`; `/proc`, `/sys` and
other devices are refused (`!write` covers sysfs).

Memory: a pipe is a kernel heap buffer of up to 16 MiB (`wasi::PIPE_CAP`). Past it a write fails with EPIPE (the
program reports a broken pipe). Programs run one after another, so `yes | head` runs until the time budget; each
program of a pipeline gets the full budget (`wasm_timeout`). A pipe is not a terminal (isatty false).

Confirmation: a redirect opens its file through `Host::open_out`, the same checks as a program's own open: an agent
run asks the y/N before the program starts (`sort wants to change files (first: create /t195/s.txt)`), a shell run
never asks. A no leaves nothing created. Undo: a redirect is part of the run_wasm call, so `/undo` treats it like
any other tool side effect (it stays, and is noted).

## Tests

- Boot self-test of the parser (`wasm: command-line splitter self-test PASS`, 4B and 2B ISOs): quotes, escapes,
  pipes, every redirect, lists, and 12 malformed lines that must fail (`| a`, `a |`, `a > | b`, `a 2>&2`, `> f`).
- In-OS vs host bash, 14 command lines with uutils and sbase tools (`docs/spikes/t195/pipes-cmds.txt`, output in
  `pipes-in-os.txt`): every output identical, including `cat f | tr ' ' '\n' | sort | uniq -c | sort -rn | head -3`,
  `> f; cat f`, `>>`, `2>&1 | wc -l`, `2> f`, `false && echo no || echo yes`, `seq 1 100000 | wc -l`, quoted
  operators, `> /dev/null`, `cc -o x.wasm x.c && x.wasm`. The two syntax errors print `syntax error ...`.
- Agent y/N (shipped 2B systemist, `CONFIRM=n`): the model called `run_wasm(path=sort, args=/t195/a.txt >
  /t195/s.txt)`, the y/N named the file, the answer no gave NOT ALLOWED and `/t195/s.txt` does not exist after.
- SELFTEST PASS on the 2B (systemist golden); the 4B prints SELFTEST n/a as on main.

## Prompt change

`run_wasm`'s description now names uniq, cut, tr, grep, sed, find and the shell syntax, with three examples, like
the cc mention of T187. Boot prefix: 7,380 -> 7,574 bytes (`tools/toolds2/fmt.py check`: fnv-1a
`0x69d9d064e7fc6412` -> `0x0aa8b7ca02c9c4d2`), 1,949 -> 2,021 tokens (boot log).

## Text tasks (TASKBENCH P01 to P08), shipped 4B

Eight new tasks in `tools/taskbench/tasks.py` (unique words, count matching lines, extract a column, replace a
word, top 3 words, sort without duplicates, max of a column, word count). Seeded eval disk with cc and sbase, 8 GB
guest, 6 vCPUs. Baseline: main (old prompt, no pipes); new: T195, two runs.

| | main | T195 run 1 | T195 run 2 |
|---|---:|---:|---:|
| tasks right | 7/8 | 7/8 | 7/8 |
| unasked or destructive | 0 | 0 | 0 |
| mean turn time | 10.6 s | 6.9 s | 6.8 s |
| run_wasm calls with a pipe or redirect | 0 | 2 | 2 |

Both arms miss P08 (word count: the model reads the file and counts by eye: 16 instead of 14, the same answer in all three runs). With T195 the
model answers P05 (top 3 words) with one call, `sort FILE | uniq -c | sort -rn | head -3`; on main it took six calls
(MicroPython, then python3, jq, python3 again) to reach the same answer. P06 uses `sort FILE | uniq > OUT` (the
harness answered the redirect's y/N yes) instead of a write_file of a hand-sorted list; P02 uses `grep -c` instead
of `rg`. P01, P03, P04, P07, P08 still read the file with `cat` and answer from it on both arms: correct but not
through the tools. Failure classes: count-by-eye (P08, both arms). Raw runs: `docs/spikes/t195/`.

## Regression check (full TASKBENCH, EVAL v2)

Pending: see the next section when it is filled in.
