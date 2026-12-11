# ringzero beta

Test builds of ringzero (current: 0.2.0, release notes in [release/NOTES.md](../release/NOTES.md)): an experimental operating system with a Qwen3.5 language model and the
Qwen3-Embedding-0.6B memory model running inside its own kernel (ring 0). It is for people who want to try the
idea and tell us what breaks. It is not a daily-driver OS: it runs in QEMU/KVM, keeps your files on one FAT32
disk image, and the model can be wrong.

## Editions

| File | Edition (boot banner) | Model | Guest RAM | Decode |
|---|---|---|---:|---:|
| `ringzero-0.2.0-4b-q4.iso` | `ringzero Qwen35@4b.q4-Qwen3@0.6b` | Qwen3.5-4B systemist (our tool-call fine-tune, since 0.1.3), MLP in Q4_0, the rest Q8_0 (**recommended**: best tool use) | 8G | about 20 tok/s |
| `ringzero-0.2.0-2b-q8.iso` | `ringzero Qwen35@2b-Qwen3@0.6b` | Qwen3.5-2B systemist Q8_0, since 0.1.3 (faster, weaker tool use) | 6G | about 34 tok/s |
| `disk.img` | - | the data disk for either ISO: 2048 MiB FAT32 (512 MiB before 0.2.0) with python3, sqlite3, jq, lua, qjs, rg, coreutils, suckless sbase's grep, sed, find, ed, tar and more, kibi and the C compiler cc in `/bin` (precompiled for Wasmtime in `/var/lib/ringzero/cwasm`), CPython's library in `/lib/python3.15`, C headers and libc in `/usr/include` and `/usr/lib`, the demo inputs in `/demo` | - | - |

Both editions include Qwen3-Embedding-0.6B for the memory index, the built-in manual with its vectors and, since
0.1.2, the goal judge (decider-0.8b tune, `boot/judge.asmbin`, off by default: `!set judge on`). The systemist agents
are LoRA fine-tunes of Qwen3.5 on ringzero's tool calls; on the sealed test (722 requests) turn outcome goes from
73.1% to 94.5% (2B, 0.1.3; 0.1.2's 2B: 88.5%) and from 85.9% to 92.7% (4B) against the stock weights
([research/SEALED_TEST_012.md](research/SEALED_TEST_012.md), [research/T141_2B_RELEASE_CHECKS.md](research/T141_2B_RELEASE_CHECKS.md)).
`make beta` takes them from `BETA_2B` and `BETA_4B` (Makefile) and refuses to build without them or the judge.

`make beta` builds all three into `build/beta` with a `SHA256SUMS` file (as `ringzero-beta-*`); `tools/release.sh
VERSION` runs it and names the files `ringzero-VERSION-*` (INFO.md, Releases). For 0.1.0: two builds from clean (kernel, MicroPython
package, manual vectors and `build/beta` deleted before each; 90 s each with the models, the Limine and MicroPython
checkouts and the WASI programs already on the box) gave the same bytes. The 0.1.0 sums below are from one build of its
release commit (the two-build check ran on an earlier commit of the same day; the builds take the commit time as
`SOURCE_DATE_EPOCH`, so rebuilding this commit from a clean checkout should give these sums):

| File | Bytes | SHA-256 |
|---|---:|---|
| `ringzero-beta-4b-q4.iso` | 4,027,955,200 | `e9ee1430abb6a68430e62548d40887dd1ef4215828c760a1ece93b3e4d396d54` |
| `ringzero-beta-2b-q8.iso` | 2,681,948,160 | `f069eb10fc6fed8164f853c9aff7140e347c1af9cb38544547d561e90f5d53a8` |
| `disk.img` | 536,870,912 | `a8ea97408859e988f5e1f8c8a678eca63beb1bb14f762fcb844762df08a10ad0` |
| `ringzero-beta-disk.img.xz` (`xz -9` of `disk.img`, for download) | 13,526,316 | `6f93d1d949ab7e15b44d6e3e8e3da387eded0ff368d024147fe0e9d9fea966f0` |

What makes it reproducible: `SOURCE_DATE_EPOCH` (default: the time of the last commit) is exported by `make beta`
and fixes the file dates xorriso writes (`--set_all_file_dates`), MicroPython's build date, the FAT volume id and
dates (`mkfs.vfat --invariant`, mtools), and the ISO's MBR disk id (Limine's `bios-install` seeds a random one from
the clock; the Makefile writes a fixed one after it). The Rust kernel, the NASM engine and the manual vectors
(`/man dump` of the pass-1 kernel) are deterministic on the same toolchain. Not covered: a different checkout path,
compiler or Rust toolchain changes the kernel bytes; the models and the WASI programs are inputs (pinned by version
and SHA-256 where downloaded, see INFO.md), not rebuilt by `make beta` when they are already there; the hashes
change with every commit (the epoch is the commit time).

## Minimum requirements

Measured on the Linux build box (Ryzen AI 9 HX 370, QEMU 10.2 with KVM, 8 vCPUs), each on a fresh copy of
`disk.img`: boot, one tool call, `!run python3 -c ...` (CPython in the WASI runtime), `!mem`.

| | 4B q4 | 2B q8 |
|---|---|---|
| guest RAM, default (`make run-*`) | 8G: 899 MiB snapshot pool | 6G: 1024 MiB pool |
| smallest guest RAM that works (1G steps) | **7G**: boots, `cpuinfo` call, python3 ok; the snapshot pool drops to 128 MiB (about 2 undo points) | **4G**: boots, `ls` call, python3 ok; pool 256 MiB |
| one step below | 6G: `model_init failed (-4)` at boot, no prompt | 3G: `model_init failed (-4)` |
| QEMU process size on the host (RSS, after the test) | 5.9 GB at 7G, 6.8 GB at 8G | 4.0 GB at 4G, 4.8 GB at 5G |
| host RAM free to start it | guest RAM + about 1 GiB (`make run-*` asks for 10 GiB free for an 8G guest) | guest RAM + about 1 GiB (8 GiB for 6G) |
| ISO size | 4,849,061,888 bytes (4.52 GiB) | 3,503,054,848 bytes (3.26 GiB) |

- **CPU**: x86-64 with AVX2, FMA, F16C and XSAVE, passed to the guest (`-cpu host`). Without any one of them the
  kernel stops at boot with `PANIC ... engine needs AVX2+FMA+F16C+XSAVE` (tested by removing each flag with
  `-cpu host,-avx2`, `-fma`, `-f16c`). AVX-512 and AVX-VNNI are not needed: `-cpu Haswell-noTSX` (AVX2 + FMA + F16C,
  no AVX-512, no VNNI) boots and runs a tool call and python3; VNNI, when present, only speeds up the prompt prefill.
- **Disk**: `disk.img` was 512 MiB (FAT32, 64 MiB used by the programs and CPython's library, 447 MiB free). Since
  0.2.0 it is 2048 MiB and also carries the C compiler and the precompiled `.cwasm` files (178 MiB): 1801 MiB free
  on a fresh copy (1687 MiB after the 4B's first boot), about 1585 MiB after a 4B session of 10 agent turns and 6 programs and its hibernation (boot cache
  111 MiB, hibernation image 106 MiB). The first
  boot writes a 96 MiB prompt cache to it and every poweroff a hibernation image (91 to 197 MiB in the tests).
- **Host**: Linux with KVM. Without KVM (TCG) it is not tested and would be far too slow.

## How to run

Copy the disk first (it keeps your files, facts and the hibernation image; one disk per running guest):

```sh
cp disk.img my-disk.img
```

Serial console in the terminal (Ctrl-A X quits QEMU; inside ringzero, `!poweroff` saves the session and stops):

```sh
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m 8G -smp 8 \
  -cdrom ringzero-0.2.0-4b-q4.iso -boot d -no-reboot -display none -serial mon:stdio \
  -drive file=my-disk.img,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

A window (framebuffer and PS/2 keyboard; `!kbd us` or `!kbd it` sets the layout), serial still in the terminal:

```sh
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m 8G -smp 8 \
  -cdrom ringzero-0.2.0-4b-q4.iso -boot d -no-reboot -vga std -display gtk -serial mon:stdio \
  -drive file=my-disk.img,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

For the 2B edition use `ringzero-0.2.0-2b-q8.iso` and `-m 6G`. The last line adds the network card (QEMU user networking); without it ringzero runs with no network. `-smp` is the number of cores the engine uses;
`-cpu host` passes AVX2, FMA and F16C to the guest. The first boot prefills the system prompt (about 20 s on
the 4B) and caches it on the disk; later boots load it. The prompt is `ringzero[main]>`: type a sentence for
the agent, `/help` for the commands, `/man TOPIC` for the manual. Examples to paste: [DEMOS.md](DEMOS.md).

From the source tree instead (Linux with KVM; tools in [INFO.md](../INFO.md#build-and-run)):

```sh
make model MODEL=4b QUANT=q4 && make model   # both models (about 14 GB of downloads), then:
make beta                                    # build/beta: both ISOs, disk.img, SHA256SUMS
```

`make beta` builds the data disk (the programs, the C compiler and their precompiled `.cwasm` files) before the
ISOs, since the kernel pins the `.cwasm` hashes; an ISO built before the apps runs every program on wasmi. The
graphical desktop (`gui` on the kernel command line, or `!write /sys/module/ringzero/parameters/gui Y`) and kernel
events are off by default. What changed: [CHANGELOG.md](../CHANGELOG.md).

## Known limits

- QEMU/KVM only. Real hardware is not a beta target; only virtio-blk, virtio-net, the serial port, PS/2 and the
  framebuffer are driven. The network is a client only (DHCP, DNS, ping, TCP and HTTPS from the shell and from
  programs); the agent has no network tools.
- The model can be wrong. Tool calls follow the tool schemas (0 malformed calls in the evals), but the model can
  pick the wrong tool or wrong values with high confidence: the `[confidence]` line catches about 5 of 8 wrong calls
  at the 0.80 line (docs/T28_RESULT.md); below it the tools that write ask y/N, program runs and reads run with a
  notice.
- Language: the system prompt asks for the language of the user's message, but after a tool result the 4B
  sometimes answers in Italian to an English request (3 of 10 in the DEMOS agent set on a fresh disk), and on a
  disk with Italian memories more often.
- After you decline a y/N, the 4B may try the same call again in the same turn; every such call asks again, and
  nothing runs without a y. The answer after a decline says it was not done, sometimes with a wrong reason.
- MicroPython (`run_code`, `!py`) has no `sqlite3`, `csv` or `statistics`: the agent sometimes tries it first and
  then switches to the WASI programs; "use sqlite3 to ..." in the request helps.
- The 2B edition calls tools less often and can answer from its own guesses ("The CPU has 4 cores" on an 8-core
  guest, without a tool call).
- Snapshot pool: every turn and every `/clear` conversation keeps a point (about 50 to 60 MiB each on the 4B). Since
  0.2.0 the 4B in 8G has an 899 MiB pool (was 1024 MiB; the Wasmtime code region takes 192 MiB): about 16 points.
  When the pool is full the oldest unnamed conversations are dropped; `/save NAME` keeps a point.
- kibi needs a terminal that answers the cursor-position query (a real terminal emulator over `nc` or the
  QEMU serial on stdio) and saves only into an existing directory.
- `make run-remote` listens on all interfaces with a fixed VNC password (`ringzero`) and an open serial port: use it
  on a trusted network only.
- A hibernation image resumes only on the same edition (model, prompt and engine); another ISO boots fresh.
- Files written by the agent's tools are at most 64 KiB; `cat` returns at most 8 KiB.
- The 0.1.3 4B systemist finishes 71 of 84 TASKBENCH tasks (0.1.2's 4B: 52); it drifts more from the base
  model (KLD 0.1100, top-1 87.35%). The 0.1.3 2B gets 15 of 16 chained requests right.
- The 0.1.3 2B is a ringzero agent, not a general function caller: with other tools and prompts it declines or asks
  too often when the offered tool fits (When2Call right-tool calls 78.9%, stock 92.5%; BFCL live_simple 58.9%, stock
  71.3%), while it rarely calls a tool that does not fit (BFCL irrelevance 95.0%). Its general text drifts more from
  the base model than 0.1.2's 2B (KLD 0.0646, top-1 88.4%).
- The goal judge is loaded even when off: the 4B in an 8G guest keeps about 755 MiB free, little room for long
  `/read` documents.
- 0.1.1 and later move ringzero's data from FAT `/sys` to `/var/lib/ringzero` at their first boot on a 0.1.0 disk
  (the saved hibernation is not resumed across that upgrade; how to check it: release/NOTES.md). The 0.1.0 ISO booted on such a disk afterwards finds an empty
  memory; INFO.md has the copy-back recipe, and what 0.1.0 writes then is kept apart (`/agentd merge-legacy`).

## Reporting issues

Open an issue on the GitHub repository with: the edition (first line of the boot banner), the host CPU
(`!cpu`), the guest RAM, what you typed, and the serial output around it (`!log 50` prints the kernel log). For a
wrong answer or a wrong tool call, the `[tool]` and `[confidence]` lines are the most useful part. Do not paste
facts you told the system that you would not publish: `/facts` lists them.

## Checklist (T34)

Run on 2026-11-27 on the Linux build box, QEMU/KVM, 8 vCPUs, one test guest at a time next to another running
guest. "Fresh disk" = a copy of the beta `disk.img`. The functional checks ran on the beta ISOs of that day; the
last kernel changes after them (the `/help` text, the snapshot pool fix) were checked again where they matter
(pool, resume, undo, tooleval, RAM).

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | ISOs and disk from the repo with `make beta`, SHA-256 sums | **pass** | three files and `SHA256SUMS` in `build/beta`, sizes and sums above |
| 2 | Bit-reproducible | **pass** | two clean builds, identical `SHA256SUMS` (what is and is not covered: above) |
| 3 | Smallest guest RAM, 4B q4 | **pass**: 7G | 7G: `cpuinfo` call and `!run python3 -c ...` -> `3.15.2 45`; 6G: `model_init failed (-4)` |
| 4 | Smallest guest RAM, 2B q8 | **pass**: 4G | 4G: `ls(path=/demo)` and python3 ok; 3G: `model_init failed (-4)` |
| 5 | CPU flags | **pass** | without AVX2, FMA or F16C: `PANIC ... engine needs AVX2+FMA+F16C+XSAVE`; `-cpu Haswell-noTSX` (no AVX-512, no VNNI): tool call and python3 ok |
| 6 | Disk image size, host RAM | **pass** | 512 MiB, 447 MiB free; QEMU RSS 5.9-6.8 GB (4B), 4.0-4.8 GB (2B) |
| 7 | Every docs/DEMOS.md block on a fresh disk, 4B q4 | **pass** after doc fixes | coreutils, ripgrep, jq, sqlite3 (one-shot and REPL), Lua (script, `-e`, REPL), python3 (`-c`, script, REPL), MicroPython lines, qjs: output as documented (`!py -f /demo/stats.py` fails with `no module named 'csv'` and `du` is unknown, both as documented). kibi: opens, edits; saving to `/notes/todo.txt` failed on a fresh disk (no `/notes`): the block now edits `/notes/home.txt`, which the setup creates (the save itself not run again). Agent block: 9 of the 10 English requests got the right tool and result; the literal translation of the sqlite request went to `run_code` and failed, so the block now uses the wording that worked ("use sqlite3 to create ...") |
| 8 | F6: language on a fresh disk | **pass** on the set, with a caveat | 5 English -> 5 English answers ("To go back one turn, type `/undo` ...", "Canberra", "This machine has 8 cores.", the /demo listing, "The sea is a vast, mysterious body of water ..."); 5 Italian -> 5 Italian ("Per ibernare il sistema, digita `/hibernate` ...", "Parigi", "La CPU ha 8 core.", "I file in /demo: ...", "Il mare e un mondo di infinite sfumature ..."). Caveat: in the agent block 3 of 10 English requests got Italian answers after a tool result (F6 note) |
| 9 | F7: declined calls | **pass** | 9 declined calls (rm twice, poweroff, reboot, forget, write_file, remember, mkdir and its retries): no answer claims success, nothing changed (`!ls`, `/facts`); a retried mkdir after a no asks again ("you declined a call in this turn ...") instead of running |
| 10 | Memory across reboot, fresh disk | **pass** | "my name is Anna and my favourite number is 4711" -> `remember` x2, `/consolidate` -> 2 facts, 1 episode; `!poweroff`; boot; `/clear`; "what is my name?" -> "Il tuo nome e Anna." (right, in Italian), "what is my favourite number?" -> 4711 |
| 11 | Hibernation resume, same state hash | **pass** | poweroff `state hash 0x6b107362c57283be`, boot `hib: resumed #30 ... (same as saved)`, `/snap` the same hash |
| 12 | Snapshot pool under many `/clear` | **pass** after a fix | before: 17 `/clear` conversations filled the 1 GiB pool and later turns, `/consolidate` and the hibernated conversation were lost; after: 22 conversations, pool at 944-959 MiB, every turn saved |
| 13 | `/undo` | **pass** | `/undo` -> `back to #1 ... 1.48 ms`, `/history` without the undone turn, `/redo` -> 1.62 ms |
| 14 | `/man` | **pass** | `/man check`: 27/27 rows byte-identical (22.6 s); `/man confidence` -> the new section (score 0.73); boot: 27 sections from the vectors in the kernel |
| 15 | `[confidence]` line | **pass** | on every call; below 0.80 a machine-changing call asks `Run it? [y/N]` |
| 16 | Speculative stats line | **pass** | `[decode] ... spec 10/11 accepted (90%) in 2 verify, 1 rollback, ... grammar 10/11` |
| 17 | tooleval, M45 protocol, SLOT=200 | **pass** | copy of a used disk without `/sys`: spike 22/30 (first call right 22, args exact 9), in-OS 23/24 (first call right 20), 0 malformed, 0 schema errors, 0 grammar lines not valid; 6 confidence questions, answered y by the harness |
| 18 | Docs complete and consistent | **pass** after fixes | INFO now lists every `/help` command (11 were missing); `/help` named the 2B on every edition (fixed); demos and examples in English (Italian only where it documents the bilingual keywords and the manual's "Asked as" lines) |
| 19 | Public text style | **pass** | no em dashes or marketing words in README.md, INFO.md, docs/BETA.md, docs/DEMOS.md; the build box address, ssh alias and machine paths were removed from INFO.md |
| 20 | Serial console typed into during boot | **pass** after a fix | input before the kernel's UART init failed its loopback self-test and left no serial console (4 of 4 boots of the 4B with the test driver); the init now retries |
| 21 | Documented QEMU command (serial) | **pass** | the "How to run" command boots the 4B ISO to the prompt with a fresh disk |
| 22 | User sign-off after their own runs | **open** | |

## Checks for 0.2.0

Run on 2026-12-11 on the Linux build box, QEMU/KVM, 8 vCPUs, one guest at a time under the VM lock, on the files of
`tools/release.sh 0.2.0` built from the release commit (674c44e, before the tag) in `build/release-0.2.0`.

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Boot, both ISOs, BIOS and UEFI, fresh disk (2B at 6G, 4B at 8G) | **pass** | 2B: `SELFTEST PASS` (the systemist golden) on both; 4B: `SELFTEST n/a` on both; banner and `/proc/version` say `0.2.0 beta` and `(Toolbox)`; `wt: Wasmtime 44.0.3 AOT, 26 pinned .cwasm`; `layout: new disk`; `boot/model.asmbin` SHA-256 `7a59253b...0cb17182` (2B) and `00353d93...af2084c1` (4B) |
| 2 | `/prefill 32` state hash | not run on the RC | pre-RC values: base 2B `0xe859887b6c814ea3`, systemist 2B `0xbbfb93f667d2d06b`, 4B `0xb329168fd5265103` |
| 3 | `/man check` | **pass** | 93/93 rows byte-identical on all four boots (8.8 s); `/man network`, `/man events`, `/man compile C` not run again on the RC |
| 4 | The DEMOS C block, rztest | **pass** | `hello from C` on all four boots; cc from `.cwasm` in 51 to 60 ms (584 ms once, on the first boot of the run); `rztest: PASS 24/24` on all four boots |
| 5 | Network (QEMU user networking) | not run on the RC | pre-RC: DHCP 10.0.2.15, `!host example.com`, `!curl https://example.com` |
| 6 | Fresh disk free space | **pass** | pristine image 1801 MiB free (461,068 4 KiB clusters); `!df` at the first prompt: 2B 1758 MiB (boot cache 42 MiB), 4B 1687 MiB (boot cache 113 MiB); MemAvailable after boot: 2B 496 MiB (BIOS) / 628 MiB (UEFI), 4B 678 / 629 MiB |
| 7 | Upgrade from the 0.1.3 disk (a copy of the release `disk.img`) | **pass** | 0.1.3 2B: `/remember colour teal`, `!write /notes/up020.txt`, `!set temperature 0.4`, `!poweroff`. 0.2.0 2B: `/facts` has the fact, the note reads back, `settings: 6 values loaded`, boot cache and hibernation rebuilt (key differs), 404 MiB free; lua runs on wasmi (`lua.cwasm is missing: wasmi`). After copying `/bin`, `/usr`, `/var/lib/ringzero/cwasm` with mtools: 224 MiB free, lua and cc from `.cwasm`, the C block works, the fact is kept, the hibernation resumes (same state hash) |
| 8 | tooleval, M45 protocol (2B q8 6G, `SLOT=200`, constrain on, confidence on, fresh disk, 120 s idle), RC ISO | **pass** (new baseline) | spike 22/30 correct, 21 first call right, 8 args exact; in-OS 30/32 correct, 29 first call right, info 8/8; calls 39 + 35; malformed 0, schema errors 0, grammar lines not valid 0. Call-round decode 62.3 / 61.5 tok/s. Pre-RC (0.1.3 and 0.2.0 ISOs): spike 21/30, 21, 8; calls 46 + 34; in-OS equal |
| 9 | tooleval, M45 protocol (4B q4 8G, same settings), RC ISO | **pass**: equal to 0.1.3 | spike 23/30 correct, 21 first call right, 9 args exact; in-OS 30/32 correct, 29 first call right, info 8/8; calls 40 + 37 (0.1.3: 37 + 37); malformed 0, schema errors 0, grammar lines not valid 0. Call-round decode 30.9 / 31.9 tok/s |
| 10 | 4B long session and hibernation, 2 GiB disk | not run on the RC | pre-RC: 10 agent turns, 6 programs; poweroff saved 7 points, 106 MiB; disk 1806 -> 1590 MiB free |
| 11 | `tools/surfaces_check.sh`, `tools/spec_gen.py --check` | **pass** | run by `tools/release.sh` |
| 12 | Release files from `tools/release.sh 0.2.0` | **pass** | both ISOs, the disk `.xz`, `SHA256SUMS`, `hf/` and `hf-models/` (3 repos) in `build/release-0.2.0`; sizes below |

Release files (`build/release-0.2.0`; the SHA-256 sums are in `SHA256SUMS` of the release, the ISOs are rebuilt after
this commit):

| File | Bytes |
|---|---:|
| `ringzero-0.2.0-4b-q4.iso` | 4,849,061,888 |
| `ringzero-0.2.0-2b-q8.iso` | 3,503,054,848 |
| `ringzero-0.2.0-disk.img.xz` | 124,385,756 |

Note on the MemAvailable values in row 6: /proc/meminfo printed 507,877 kB (2B BIOS), 643,369 kB (2B UEFI),
694,269 kB (4B BIOS), 644,417 kB (4B UEFI); MiB above = kB / 1024.

## Checks for 0.1.3

Run on 2026-12-08 on the Linux build box, QEMU/KVM, 8 vCPUs, one guest at a time under the VM lock, on the files of
`tools/release.sh 0.1.3` built from the release commit (47f3b51, tag v0.1.3). This section was written after the tag.

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Model files in the ISOs | **pass** | `boot/model.asmbin` SHA-256 `7a59253b...0cb17182` (2B systemist, T137 step 18,600) and `00353d93...af2084c1` (4B systemist, T140 step 20,600) |
| 2 | Boot, both ISOs, BIOS and UEFI, fresh disk (2B at 6G, 4B at 8G) | **pass** | 2B: `SELFTEST PASS` (the systemist golden) on both; 4B: `SELFTEST n/a` (the goldens are the 2B's); banner and `/proc/version` say `0.1.3 beta` and `(Think Twice)`; `layout: new disk` |
| 3 | rztest (`!run rztest check A "B C"`) | **pass** | `rztest: PASS 24/24` on all four boots |
| 4 | Guest RAM with the judge | **pass** | `/proc/meminfo` MemAvailable after boot: 4B 8G 751 MiB (BIOS), 702 MiB (UEFI); 2B 6G 694 / 645 MiB |
| 5 | Upgrade from the 0.1.2 disk | **pass** | 0.1.2 2B ISO on a copy of the 0.1.2 `disk.img`: `/remember colour teal`, `!write /notes/up013.txt`, `!poweroff`. 0.1.3 2B boot: `/facts` lists `colour = teal`, the note reads back, `/agentd` 1 fact and the old journal; the 0.1.2 hibernation image is not resumed (key differs), `settings: no ... defaults`. `!set temperature 0.4`, `!poweroff`; the next boot (0.1.3 4B) logs `settings: 6 values loaded`, the file holds `temperature=0.4` |
| 6 | tooleval, M45 protocol (4B q4 8G, `SLOT=200`, constrain on, confidence on, fresh disk, 120 s idle) | **reported** (new 4B, not compared for equality) | spike 23/30 correct, 21 first call right, 9 args exact; in-OS 30/32 correct, 29 first call right, info 8/8; calls 37 + 37; malformed 0, schema errors 0, grammar lines not valid 0 |
| 7 | `tools/surfaces_check.sh`, `tools/spec_gen.py --check` | **pass** | run by `tools/release.sh` |

## Checks for 0.1.2

Run on 2026-12-01 on the Linux build box, QEMU/KVM, 8 vCPUs, one guest at a time under the VM lock, on `make beta`
of the release branch (the systemist agents and the judge, docs/research/SEALED_TEST_012.md). The final files of
`tools/release.sh 0.1.2` were built after the commit that records these results (the build takes the commit time as
its epoch) and booted again.

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Boot, both ISOs, BIOS and UEFI, fresh disk (2B at 6G, 4B at 8G) | **pass** | 2B: `SELFTEST PASS` (the systemist 2B gives the golden reply too; banner at 14.9 s BIOS, 26.0 s UEFI); 4B: `SELFTEST n/a` (the golden reference is the 2B), prompt reached (banner at 16.2 s BIOS, 34.6 s UEFI); banner and `/proc/version` say `0.1.2 beta` |
| 2 | Judge shipped, off by default | **pass** | banner `judge decider-0.8b (776 MiB), !set judge on`; `judge: state and readout self-test PASS`; thresholds 0.749 (2B) and 0.353 (4B); `/proc/judge` `judge: off`; `!set judge on` -> `judge = on (...)`, `/proc/judge` `judge: on` |
| 3 | A judged turn, 4B | **pass** | "how many cores does this machine have?" -> `cpuinfo()`, "This machine has 8 CPU cores ..."; `[judge] P(goal reached) 0.990 >= 0.353: done`, 0.9 s; `/proc/judge` `turns judged: 1 done` |
| 4 | rztest (`!run rztest check A "B C"`) | **pass** | `rztest: PASS 24/24` on all four boots |
| 5 | Guest RAM with the judge, 4B in 8G | **pass** | `/proc/meminfo` after boot: `MemAvailable: 769125 kB` (751 MiB) |
| 6 | Model files | **pass** | `boot/model.asmbin` SHA-256 `2b382359...1a894a51` (2B) and `c42e1422...1a71bb47` (4B), `boot/judge.asmbin` `f03078dd...a0107211`; the same files re-exported from the merged weights staged for Hugging Face are byte-identical |
| 7 | `tools/surfaces_check.sh`, `tools/spec_gen.py --check`, `openspec validate --specs --strict` | **pass** | |

Not run for 0.1.2: the upgrade from a 0.1.1 disk and the tooleval M45 run (the sealed test covers the agents).

## Checks for 0.1.1

Run on 2026-11-28 on the Linux build box, QEMU/KVM, 8 vCPUs, one test guest at a time next to an unrelated
running VM, on the files of `tools/release.sh 0.1.1` (INFO.md, Releases). The final files were rebuilt after the
commit that records these results (the build takes the commit time as its epoch); they were booted again before publishing.

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Boot, both ISOs, BIOS and UEFI, fresh disk | **pass** | 2B: `SELFTEST PASS` (BIOS banner at 12.8 s, UEFI 26.4 s); 4B: self-test ids printed (the golden reference is the 2B), prompt reached; banner, `/proc/version` and `/etc/os-release` say `0.1.1 beta` |
| 2 | Fresh disk | **pass** | `layout: new disk, ringzero's data goes to /var/lib/ringzero`; `/agentd`: `stores /var/lib/ringzero/mem`; `!ls /var/lib/ringzero`: `mem/`, `layout`, `bootsnap.bin` |
| 3 | rztest (`!run rztest check A "B C"`) | **pass** | `rztest: PASS 20/20` on both editions. The test disk carried an rztest.wasm from before T55 (make wasm-apps kept an old build); `tools/wasm_apps.sh` now rebuilds it when its source changes, so the final disk has the T55 checks |
| 4 | Upgrade from a 0.1.0 disk | **pass** | 0.1.0 2B ISO on a copy of the 0.1.0 `disk.img`: two `/remember` facts, a note, one turn, `!poweroff`. First 0.1.1 boot: `layout: copied /sys/mem/journal.log ... (170 B, verified)`, `facts.log (82 B, verified)`, commit marker, `layout: migrated 2 files, 0 KiB, 2 old caches dropped`; `/facts` lists both facts, `/agentd` `journal 5 records, 2 facts`, the note is intact, `/search dog Pixel` ranks the fact first (cos 0.747). Second boot: no `layout:` line, boot cache hit, the same facts |
| 5 | tooleval, M45 protocol (4B q4 8G, `SLOT=200`, constrain on, confidence on, fresh disk, 120 s idle) | **pass**: equal to main | spike 24/30 correct, 22 first call right, 9 args exact; in-OS 26/32 correct, 24 first call right, info 5/8; calls 42 + 36; malformed 0, schema errors 0, grammar lines not valid 1; decode of the call rounds 20.4 / 19.2 tok/s (lower than on main: the box was shared, 84% RAM in use) |
| 6 | `tools/surfaces_check.sh` | **pass** | |
