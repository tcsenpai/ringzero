# ringzero 0.2.0 "Toolbox" (beta)

Fifth beta of ringzero, the Toolbox Release: an experimental x86-64 operating system where a language model (Qwen3.5) and an
embedding model (Qwen3-Embedding-0.6B) run in ring 0 on one inference engine written in assembly. This release is
about programs: the preinstalled programs run precompiled on Wasmtime, a C compiler is on the data disk, and the
system gets a client network, a graphical desktop and kernel events. The models are the 0.1.3 ones.

Website: https://tcsenpai.github.io/ringzero-site/

## Downloads

| File | Where | What |
|---|---|---|
| `ringzero-0.2.0-4b-q4.iso` | Hugging Face: https://huggingface.co/Pleistocene/ringzero | recommended: the 4B systemist (Q4 MLP) + Qwen3-Embedding-0.6B + the goal judge |
| `ringzero-0.2.0-2b-q8.iso` | Hugging Face | the 2B systemist (Q8) + Qwen3-Embedding-0.6B + the goal judge: smaller and faster |
| `ringzero-0.2.0-disk.img.xz` | this release | data disk with python3, sqlite3, jq, lua, QuickJS, ripgrep, coreutils, suckless sbase's grep, sed, find, ed, tar and more, an editor, the C compiler and the demo files, plus their precompiled `.cwasm` files |
| `SHA256SUMS` | both | checksums of every file |

The agent models, the embedder and the goal judge are unchanged since 0.1.3; their weights in standard format are
in the Hugging Face collection "ringzero" (`Pleistocene/ringzero-qwen3.5-2b-systemist`,
`Pleistocene/ringzero-qwen3.5-4b-systemist`, `Pleistocene/ringzero-decider-0.8b-judge`), the engine files
(`.asmbin`) in `Pleistocene/ringzero` under `models/`.

## What changed

### Programs on Wasmtime

The programs on the data disk (python3, sqlite3, jq, lua, qjs, rg, coreutils, suckless sbase's grep, sed, find, ed, tar and more, kibi, cc and the GUI demos) are
compiled ahead of time on the build machine and run on Wasmtime 44 in ring 0. The kernel carries the SHA-256 of
every `.cwasm` file and refuses any other; a program without a matching file (anything you build with `cc`, or a
program whose `.cwasm` is missing) runs on the wasmi interpreter as before.
`/sys/module/ringzero/parameters/wasm_engine` switches between `wasmtime` and `wasmi`.

Same boot, wasmi against Wasmtime:

| | wasmi | Wasmtime |
|---|---:|---:|
| Lua, fib.lua | 3.5 s | 0.20 s |
| jq on a 446 KB file | 987 ms | 68 ms |
| sqlite3 script | 2.6 s | 0.42 s |
| a Lua source file compiled by cc (lvm.c) | 1.18 s | 0.17 s |
| Python start | 2.1 s | 0.10 s |

Ctrl-C and the time budget (`wasm_timeout`) work on both engines. Compiled code lives in a separate write-xor-execute
region and kernel data is mapped no-execute. File writes by programs now reach the disk at close or fsync instead of
at every write: 5,000 small writes went from 18.9 s to 1.6 s, and a power cut can lose data a program has not yet
closed or synced. XCC's test suite passes 202 of 203 and Lua's 24 of 28 test files, as on wasmi.

### A C compiler

`/bin/cc` is XCC's compiler (C11) built for WASI, with its headers in `/usr/include` and its libc in `/usr/lib`:

```
!write /tmp/hello.c #include <stdio.h>\nint main(void) { puts("hello from C"); return 0; }\n
!run cc -o /tmp/hello.wasm /tmp/hello.c
!run /tmp/hello.wasm
```

On the release build that compile takes 54 ms. The libc was patched for speed (a size-class malloc, 4 KiB stream
buffers): hello.c went from 604 to 54 ms and a 40 to 88 s compile of Lua's lvm.c to 1.2 s on wasmi. cc builds
itself on ringzero, byte-identical to the host build, and Lua 5.4 can be built on ringzero from `make lua-src`.
Programs that use setjmp/longjmp run: their legacy exception instructions are lowered to plain wasm at load.

The agent knows about cc (the manual has a "Compiling C" section and `run_wasm` names it), and its program budget
follows `wasm_timeout` (60 s by default, was 10 s). The 0.1.3 models were not trained for it: on the 12 C tasks
added to TASKBENCH the 2B systemist completes 2 (the base 2B 0). The prompt change behind this was checked on the
2B systemist: TASKBENCH 51 to 55 of 87 tasks, EVAL v2 turn outcome 357 to 358 of 380 and 114 to 116 of 132, no
category dropping by more than one item.

### Network

With a virtio-net card (QEMU: `-netdev user,id=n0 -device virtio-net-pci,netdev=n0`) the system takes an address by
DHCP at boot. `!ip`, `!ping`, `!host` and `!curl` (HTTP and HTTPS, certificates checked against Mozilla's roots)
work from the shell; `/proc/net` and `/sys/class/net/eth0` show the link; programs open `/dev/tcp/HOST/PORT` and
`/dev/tls/HOST/PORT`, and a program the agent runs asks y/N before it opens one. It is a client only and the agent
has no network tools. Without a network card nothing changes.

### Graphical desktop

`!write /sys/module/ringzero/parameters/gui Y` (or `gui` on the kernel command line) turns on the GraphicServer:
the console moves into a center panel with agent, shell and log tabs, and side panels show the system (clock, CPU
load, RAM, decode speed), events, the network and the files the shell or the agent last worked in. The PS/2 mouse
selects tabs and opens files and folders. A program that opens `/dev/gs/new` gets its own tab (`!run gsclock`). Off
by default; when off, nothing changes.

### Kernel events

`!write /sys/module/ringzero/parameters/events Y` lets the kernel start an agent turn by itself when the disk
crosses `event_disk_pct` percent used (default 90) or when a timer set in `event_timer` expires. Each event has its
own allowed tools and a minimum gap, the payload is filtered against injected instructions, changes still ask y/N,
and `/proc/agentd/events` logs every step. Off by default.

### Engine

- **Upstream llm.asm engine work**: a dynamic-chunk thread pool, exact block sums, and an AVX-512 VNNI batched
  prefill. On a 12-vCPU AVX-512 VNNI host: prefill 2B 223 to 470 tok/s and 4B 86 to 176; decode 2B 33.2 to 37.6 and
  4B 19.3 to 21.7 tok/s. TASKBENCH unchanged within its confidence interval.
- **Thread counts per phase**: `/sys/module/ringzero/parameters/prefill_threads` and `decode_threads`. Under a
  hypervisor decode uses 3/4 of the CPUs by default: with 8 vCPUs decode +3.0% (2B) and +4.7% (4B) when the host has
  spare cores. The state hashes are the same for every count.
- **Embedder on the batched prefill**: a query embedding takes 34 ms instead of 196, bit for bit the same; a boot
  check falls back to one token per pass on any difference.
- **Memory search on every core**: `/search` over 435 entries 936 to 210 us, same hits.
- **CPU topology** in `/sys/devices/system/cpu/cpuN/topology/` and `/proc/cpuinfo`.

An experimental GPU build (`make iso GPU=1`, NVIDIA GA10x) exists in the source tree for test builds only; the
release images do not include it.

## Upgrading from 0.1.3

Boot the 0.2.0 ISO on your 0.1.3 disk. Facts, episodes, the journal, the memory index and the `!set` values are
kept. The boot prompt changed, so the boot cache is rebuilt once and a hibernated 0.1.3 session is not resumed. The
old disk has no C compiler and no `.cwasm` files, so its programs run on wasmi; to get them, copy `/bin`, `/usr`
and `/var/lib/ringzero/cwasm` from the 0.2.0 disk with mtools while no guest is running, or start from the new
disk. An old disk keeps its size: a 512 MiB 0.1.3 disk had 404 MiB free on its first 0.2.0 boot and 224 MiB after
that copy, enough for the 2B edition; the 4B edition needs room for its boot cache (113 MiB) and a hibernation
image (up to 197 MiB), so use the new disk for the 4B. The new disk is 2 GiB.

## Requirements

Measured on QEMU/KVM, 8 vCPUs (details in docs/BETA.md):

| | 4B q4 | 2B q8 |
|---|---|---|
| guest RAM (default) | 8 GB | 6 GB |
| host RAM free | guest RAM + about 1 GB | guest RAM + about 1 GB |

- CPU: x86-64 with AVX2, FMA, F16C and XSAVE, passed to the guest (`-cpu host`). AVX-512 and VNNI are not needed;
  VNNI speeds up the prompt prefill.
- Linux host with KVM. The data disk is now 2 GiB (was 512 MiB), 1801 MiB free on a fresh copy (1687 MiB after
  the 4B's first boot writes its boot cache; the `.cwasm` files take 178 MiB); `ringzero-0.2.0-disk.img.xz` is 124 MB.

## Run

Verify and unpack:

```sh
sha256sum -c SHA256SUMS --ignore-missing
xz -d ringzero-0.2.0-disk.img.xz && cp ringzero-0.2.0-disk.img my-disk.img
```

Serial console in the terminal (Ctrl-A X quits; `!poweroff` inside ringzero saves the session), with the network:

```sh
qemu-system-x86_64 -enable-kvm -cpu host -M q35 -m 8G -smp 8 \
  -cdrom ringzero-0.2.0-4b-q4.iso -boot d -no-reboot -display none -serial mon:stdio \
  -drive file=my-disk.img,if=none,id=disk0,format=raw -device virtio-blk-pci,drive=disk0 \
  -netdev user,id=n0 -device virtio-net-pci,netdev=n0
```

For a window replace `-display none` with `-vga std -display gtk`, then `!write /sys/module/ringzero/parameters/gui Y`
for the desktop. For the 2B use `ringzero-0.2.0-2b-q8.iso` and `-m 6G`. Then type a sentence, `/help`, or
`/man TOPIC`. Examples: docs/DEMOS.md.

## Known limits

- **Smaller snapshot pool on the 4B**: the Wasmtime code region takes 192 MiB, so the 4B in 8 GB gets an 899 MiB
  snapshot pool instead of 1024 MiB (the pool now takes what fits instead of halving to 512 MiB). Each point takes
  about 52 MiB: 10 agent turns used 634 MiB (11 points), about 16 points fit. The 2B in 6 GB keeps its 1024 MiB pool.
- After that 4B session the boot cache (111 MiB) and the hibernation image (106 MiB, 7 points) took 216 MiB of the
  2 GiB disk: 1801 MiB free before, about 1585 MiB after. On a 512 MiB disk the same session left 57 MiB free.
- **The agent is weak at C**: the 0.1.3 models were not trained for the compiler (2 of 12 C tasks done on the 2B).
  `!run cc` from the shell is the reliable way.
- Programs built by `cc` run on wasmi, not Wasmtime: slower than the preinstalled ones.
- Data a program wrote but did not close or sync can be lost on a power cut (`!poweroff` is safe).
- The network is a client only; the agent cannot use it. Only QEMU user networking was tested.
- QEMU/KVM only, no real-hardware support yet.
- The model limits of 0.1.3 apply unchanged (release notes of v0.1.3): the systemist models are ringzero agents,
  not general function callers, and drift further from the base models than 0.1.2's.
- `make run-remote` exposes a serial port and VNC on all interfaces: trusted networks only.
- A hibernated session resumes only on the same edition and build.
- Full list: docs/BETA.md.

## Credits

The inference engine is llm.asm by Alexey Fateev (alesha-pro), extended for Qwen3.5; this release takes its thread
pool, block sums, VNNI prefill and GPU driver work. The C compiler is XCC by tyfkda. Programs run on Wasmtime (Bytecode
Alliance) and wasmi; the network stack is smoltcp, TLS is rustls.

## Licenses

ringzero is GPL-2.0-or-later. The engine (llm.asm by alesha-pro) is MIT. Wasmtime is Apache-2.0 WITH
LLVM-exception, smoltcp 0BSD, rustls and the RustCrypto crates Apache-2.0, ISC or MIT, webpki-roots
CDLA-Permissive-2.0, XCC MIT, Lua MIT. The Qwen weights and the systemist fine-tunes are Apache-2.0; the goal judge
is a fine-tune of Mapika/decider-0.8b, Apache-2.0. Details: LICENSE.md on the Hugging Face page, INFO.md and
`/usr/share/licenses` on the data disk.
