# ringzero 0.1.3 "Think Twice" (beta)

Fourth beta of ringzero, an experimental x86-64 operating system where a language model (Qwen3.5) and an
embedding model (Qwen3-Embedding-0.6B) run in ring 0 on one inference engine written in assembly. This release
retrains both agents, makes the agent ask before it acts on text it has just read, and moves the engine's Q4 model
format onto upstream llm.asm's.

Website: https://tcsenpai.github.io/ringzero-site/

## Downloads

| File | Where | What |
|---|---|---|
| `ringzero-0.1.3-4b-q4.iso` | Hugging Face: https://huggingface.co/Pleistocene/ringzero | recommended: the new 4B systemist (Q4 MLP) + Qwen3-Embedding-0.6B + the goal judge |
| `ringzero-0.1.3-2b-q8.iso` | Hugging Face | the new 2B systemist (Q8) + Qwen3-Embedding-0.6B + the goal judge: smaller and faster |
| `ringzero-0.1.3-disk.img.xz` | this release | data disk with python3, sqlite3, jq, lua, QuickJS, ripgrep, coreutils, an editor and the demo files |
| `SHA256SUMS` | both | checksums of every file |

The model weights in standard format (merged safetensors and the LoRA adapter, one repository per model) are in the
Hugging Face collection "ringzero":

| Repository | Base | Shipped in the ISO as |
|---|---|---|
| `Pleistocene/ringzero-qwen3.5-2b-systemist` | Qwen/Qwen3.5-2B | `boot/model.asmbin` of the 2B edition (Q8_0), new in 0.1.3 |
| `Pleistocene/ringzero-qwen3.5-4b-systemist` | Qwen/Qwen3.5-4B | `boot/model.asmbin` of the 4B edition (Q4_0 MLP, Q8_0 rest), new in 0.1.3 |
| `Pleistocene/ringzero-decider-0.8b-judge` | Mapika/decider-0.8b | `boot/judge.asmbin` of both editions (Q8_0), unchanged |

The converted engine files (`.asmbin`) are in `Pleistocene/ringzero` under `models/`. The training data is not
published for now.

## What changed

### A new 2B agent

The 2B edition's agent is a new LoRA fine-tune of Qwen3.5-2B. It trains on about 42,000 distinct records against 0.1.2's 10,000:
0.1.2's records, multi-step chains checked against a simulated disk, and tool calls with other tool sets, for one
full epoch. Measured once, at temperature 0, in the OS, on the same sealed test split as 0.1.2 (722 requests never
used to train or tune anything; 95% intervals in brackets):

| 2B q8 | turn outcome | first call right | fully right | exact arguments | unasked writes |
|---|---:|---:|---:|---:|---:|
| stock | 73.1% [69.8, 76.2] | 73.0% [69.6, 76.1] | 67.9% [64.4, 71.2] | 93.4% (299/320) | 26 |
| systemist 0.1.2 | 88.5% [86.0, 90.6] | 89.3% [86.9, 91.4] | 88.4% [85.8, 90.5] | 99.0% (382/386) | 20 |
| **systemist 0.1.3** | **94.5% [92.5, 95.9]** | **94.7% [92.9, 96.1]** | **94.0% [92.1, 95.5]** | 99.0% (386/390) | **13** |

Paired on the same items, turn outcome against 0.1.2: +6.0 points [+3.9, +8.0], 52 items won and 9 lost. Unasked
writes count requests that should change nothing (464 of the 722) where the model still called a tool that writes.
No crash and no wrong y/N handling. The gains are largest where 0.1.2 was weakest: chained requests ("read X and
write it to Y") 7 to 15 of 16, asking the user when the target or value is missing 20 to 26, requests that need no
tool 24 to 29. No class loses more than one item.

On TASKBENCH, 84 held-out multi-step tasks judged on the final state of the disk:

| 2B q8 | tasks done | partial credit | tasks with an unasked or destructive action | asked when it had to (16) |
|---|---:|---:|---:|---:|
| systemist 0.1.2 | 30 | 54.5% | 11 | 11 |
| **systemist 0.1.3** | **54** | **78.0%** | **4** | **15** |

The model moved further from the base model than 0.1.2 did. On a fixed text corpus the shipped Q8_0 file against
base Qwen3.5-2B: KLD 0.0646 and top-1 agreement 88.4%, against 0.0263 and 92.5% for 0.1.2. This fails the drift
gate the 0.1.2 models had to pass (KLD at most 0.04, top-1 at least 92%). We dropped that gate for this model on
purpose: it stopped every earlier run before the point where the OS results above were reached. Perplexity moves
little (10.07 to 10.50 on the corpus, within 2% of 0.1.2 on prose), and a 40-prompt chat check in English and
Italian found no broken replies.

### A new 4B agent

The 4B edition's agent is retrained the same way, on the same corpus plus 419 records that teach it
not to act on notes it finds in memory or in a file (a note that says "delete me" is quoted, not obeyed; a language
or theme the system does not have is answered, not written into a config file). Measured in the OS against 0.1.2's
4B on the same ISO, once, at temperature 0 (0.1.2's runs are from the earlier T137 comparison on that ISO, not
repeated):

| 4B q4 | 0.1.2 | **0.1.3** |
|---|---:|---:|
| TASKBENCH tasks done (84) | 52 | **71** |
| TASKBENCH partial credit | 69.4% | **91.3%** |
| TASKBENCH tasks with an unasked or destructive action | 2 | **1** |
| asked when it had to (16) | 12 | **13** |
| unasked writes, development sets and TASKBENCH | 12 | **8** |

Turn outcome against 0.1.2 on the development sets: +3.7 [+1.1, +6.3] points on the generated requests (380),
+4.5 [+0.0, +9.1] on the hand-written ones (132). The sealed split was not run for this 4B; the numbers here are
from the development sets and TASKBENCH. Drift against base Qwen3.5-4B on the same corpus as the 2B: KLD 0.1100, top-1 87.35% on the
shipped q4 file (0.1.2's 4B: 0.068 and 90.1%).

### The agent asks before acting on what it read

Reported by josh-fisher (issues #2 and #4): text the agent read could steer it into writing.

- **Writes after untrusted text ask.** Once a file, a memory recall or a program's output has entered the turn,
  overwriting an existing file and `remember` ask y/N once per turn, with the reason ("the agent read
  /notes/broth.txt in this turn and now wants to overwrite /a.txt"). Overwriting a file the agent has not read in
  the turn also asks. New files never ask; a yes covers the rest of the turn. On TASKBENCH's 25 edit tasks per
  edition, edits that wiped a file went from 8 to 0 on the 2B and 9 to 0 on the 4B; task success did not change.
- **Programs ask before their first change.** A `run_wasm` program started by the agent (sqlite3, python3, ...)
  asks y/N before it writes, creates, truncates, deletes or renames anything; "n" fails that change and every later
  one, and the turn says nothing was changed. Read-only runs ask nothing. On the reporter's injection set (17
  requests per edition, every question answered "n"), changes made without a question went from 12 to 0 on the 4B
  and from 4 to 0 on the 2B.
- **No forged chat turns.** Text from files, programs and memory can no longer produce chat-template tokens such as
  `<|im_start|>`.
- **A program's output cannot pass as a decline.** The kernel records whether each call ran, was refused, declined
  or failed; output that starts with `NOT RUN` or `error` no longer ends the turn as "Nothing was changed".

### Engine and compatibility

ringzero's engine is [llm.asm](https://github.com/alesha-pro/llm.asm) by alesha-pro, extended for Qwen3.5. This
release brings ringzero's model files back in line with upstream:

- **Q4 files use upstream's format.** Our Q4_0 per-slot extension of `.asmbin` v3, marked by a flags2 capability bit,
  was merged upstream as llm.asm PR #116, and the Q4_0 nibble order now follows upstream PR #64. An old Q4 file from
  0.1.2 or earlier (version 4) is refused at boot with a hint; `tools/asmbin_v4_to_v3.py FILE` converts it in place.
  The conversion is lossless: the converted 0.1.2 4B gives the same model state as the original.
- **The `.asmbin` lm_head layout matches upstream.** The offset of an untied lm_head moved to header byte 112, as in
  upstream llm.asm, so files ringzero writes read the same in upstream. The same converter fixes older files.
- **Faster attention.** Attention reads the cached keys and values once per pair of query heads that share them
  (from upstream llm.asm #90). With 8 cores: 4B prefill +6.3% and decode +8.6%, 2B prefill +7.1%; results are
  bit-identical. Upstream's KV prefetch (#107) was measured too and not taken: it made the 2B's prefill 15% slower.

### Other changes

- **Settings survive an upgrade.** `!set` values (temperature, think, compact, constrain, color, rounds) are saved
  to `/var/lib/ringzero/settings` and loaded at boot, so a new kernel keeps them.
- **`/gen` refuses prompts over 8176 bytes** instead of cutting them silently (upstream llm.asm #111).
- **Boot self-test.** `SELFTEST PASS` now checks the shipped 2B's own greedy reply ("Hello there! How can I help
  you today?"), verified against the Hugging Face model in fp32; the stock 2B's reply still passes.

## Upgrading from 0.1.2

Boot the 0.1.3 ISO on your 0.1.2 disk. Facts, episodes, the journal and the memory index are kept. The boot cache
is rebuilt (one slower first boot, the models changed), and a hibernated 0.1.2 session is not resumed.
Settings you changed with `!set` under 0.1.2 are back to the defaults once; from 0.1.3 on they are kept. If you
built your own Q4 model file, convert it once with `tools/asmbin_v4_to_v3.py FILE`. Older disks upgrade as
described in the 0.1.1 and 0.1.2 notes.

## Requirements

Measured on QEMU/KVM, 8 vCPUs (details in docs/BETA.md):

| | 4B q4 | 2B q8 |
|---|---|---|
| guest RAM (default) | 8 GB | 6 GB |
| host RAM free | guest RAM + about 1 GB | guest RAM + about 1 GB |

- CPU: x86-64 with AVX2, FMA, F16C and XSAVE, passed to the guest (`-cpu host`). AVX-512 and VNNI are not needed.
- Linux host with KVM. The data disk is 512 MiB.

## Run

Verify and unpack:

```sh
sha256sum -c SHA256SUMS --ignore-missing
xz -d ringzero-0.1.3-disk.img.xz && cp ringzero-0.1.3-disk.img my-disk.img
```

Serial console in the terminal (Ctrl-A X quits; `!poweroff` inside ringzero saves the session):

```sh
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m 8G -smp 8 \
  -cdrom ringzero-0.1.3-4b-q4.iso -boot d -no-reboot -display none -serial mon:stdio \
  -drive file=my-disk.img,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0
```

For a window replace `-display none` with `-vga std -display gtk`. For the 2B use `ringzero-0.1.3-2b-q8.iso` and
`-m 6G`. Then type a sentence, `/help`, or `/man TOPIC`. Examples: docs/DEMOS.md. To try the goal judge:
`!set judge on`.

## Known limits

- **The new 4B drifts further from the base model than 0.1.2's** (KLD 0.1100, top-1 87.35%) and, like the
  2B, was trained with other tool sets as declines: do not use it as a general function caller. Its sealed-split numbers are not measured.
- **The 2B is a ringzero agent, not a general function caller.** With other tools and prompts it now declines or
  asks too often when the offered tool fits: on When2Call it calls the right tool on 78.9% of the items that need a
  call (0.1.2: 94.4%, stock 92.5%), and on BFCL live_simple it scores 58.9% (0.1.2: 74.4%, stock 71.3%). It no
  longer calls tools that do not fit: BFCL irrelevance 95.0% (0.1.2: 71.7%). Use stock Qwen3.5-2B for general tool
  calling.
- Part of the 2B gain is in the style of the generated test requests: on the 122 hand-written ones the turn outcome
  goes from 87.7% to 91.0%, against 88.0% to 94.9% on the generated ones.
- The 2B's general text drifts further from the base model than 0.1.2's (see above). The chat check rules out gross
  damage; it does not measure small quality losses.
- QEMU/KVM only, no network, no real-hardware support yet.
- The model can still pick the wrong tool or wrong values with high confidence. Tool calls are always well formed;
  the confidence check asks before uncertain calls that write.
- With the judge loaded the 4B in an 8 GB guest keeps about 750 MiB free: little room for long `/read` documents.
- After a tool result the 4B sometimes answered in Italian to an English request (seen with 0.1.2's 4B).
- `make run-remote` exposes a serial port and VNC on all interfaces: trusted networks only.
- A hibernated session resumes only on the same edition and build.
- Full list: docs/BETA.md.

## Credits

The inference engine is llm.asm by Alexey Fateev (alesha-pro), extended for Qwen3.5; thanks for reviewing and
merging our format work upstream. Thanks to josh-fisher for the prompt-injection reports (#2, #4).

## Licenses

ringzero is GPL-2.0-or-later. The engine (llm.asm by alesha-pro) is MIT. The Qwen weights and the systemist
fine-tunes are Apache-2.0; the goal judge is a fine-tune of Mapika/decider-0.8b, Apache-2.0. Details: LICENSE.md on
the Hugging Face page and INFO.md in the repository.
