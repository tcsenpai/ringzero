# build-options Specification

## Purpose
The build-time options of ringzero: Makefile variables (MODEL, QUANT, EMBED, GUEST_MEM, MANUAL_VECTORS, CONF_ASK, ROUNDS, DISK_MB and the run targets' limits) and the RINGZERO_* environment variables the kernel build reads, with their accepted values and defaults.

## Requirements

### Requirement: MODEL and QUANT select the edition
`MODEL` SHALL accept 2b, 4b or a path to an .asmbin file, default 2b; for 2b and 4b, `QUANT` SHALL accept q8 (every matrix Q8_0), q4 (MLP Q4_0, the rest Q8_0) or q4all (every projection Q4_0, embed and lm_head Q8_0), default q8, and any other QUANT SHALL stop the build with `QUANT must be q8, q4 or q4all`.
Source: Makefile MODEL, QUANT, MODEL_FILE

#### Scenario: Bad QUANT
- **WHEN** the user runs `make iso QUANT=q2`
- **THEN** make stops with the QUANT error

#### Scenario: Custom model file
- **WHEN** the user runs `make iso MODEL=models/x.asmbin`
- **THEN** that file is the boot model and the edition is `ringzero (custom model)`

### Requirement: Edition name
The build SHALL pass the edition name to the kernel in RINGZERO_EDITION: `ringzero Qwen35@<size>-Qwen3@0.6b (Think Twice)` for q8, with `.q4` or `.q4all` after the size for the Q4 builds; a kernel built without it SHALL use `ringzero Qwen35@2b-Qwen3@0.6b (Think Twice)`.
Source: Makefile EDITION, target kernel; kernel/src/main.rs EDITION; kernel/build.rs main

#### Scenario: 4B q4
- **WHEN** the user runs `make iso MODEL=4b QUANT=q4`
- **THEN** the boot banner names `ringzero Qwen35@4b.q4-Qwen3@0.6b (Think Twice)`

### Requirement: EMBED
`EMBED` SHALL name the embedder file, default models/qwen3-embed-0.6b-q8_0-v3.asmbin, copied into the ISO as boot/embed.asmbin.
Source: Makefile EMBED, target iso

#### Scenario: Default embedder
- **WHEN** the user runs `make iso` without EMBED
- **THEN** the ISO holds the Qwen3-Embedding-0.6B Q8_0 file

### Requirement: GUEST_MEM and MIN_AVAIL_MB
`GUEST_MEM` SHALL default to 6G, and to 8G for every 4b build; run-remote and run-local SHALL refuse to start when the build box has less available memory than MIN_AVAIL_MB (8192 by default, 10240 for 4b, 11264 for 4b q8).
Source: Makefile GUEST_MEM, MIN_AVAIL_MB, target run-remote, target run-local

#### Scenario: Not enough memory
- **WHEN** the box has 6000 MiB available and the user runs `make run-remote`
- **THEN** make prints `refusing: only 6000 MiB available (want > 8192 for a 6G guest)` and no guest starts

### Requirement: MANUAL_VECTORS
`MANUAL_VECTORS` SHALL default to 1, which builds a first ISO without vectors, boots it headless to write build/manvec.bin, and links that file into the kernel through RINGZERO_MANVEC; 0 SHALL build without vectors (the manual is embedded at the first boot).
Source: Makefile target model, target kernel; kernel/build.rs main

#### Scenario: No vectors
- **WHEN** the user runs `make iso MANUAL_VECTORS=0`
- **THEN** no headless pass runs and `/man check` reports `not built in (MANUAL_VECTORS=0)`

### Requirement: CONF_ASK
`CONF_ASK` SHALL set, through RINGZERO_CONF_ASK, the percent below which a low-confidence call of a tool that writes asks first: an integer clamped to 0..100, 80 when unset or empty; a value with a character that is not a digit SHALL fail the kernel build. A change of the value SHALL rebuild the kernel.
Source: Makefile target kernel; kernel/src/agent.rs CONF_LO, env_num; kernel/build.rs main

#### Scenario: Default
- **WHEN** the user runs `make iso`
- **THEN** CONF_LO is 0.80

#### Scenario: Clamp
- **WHEN** the user runs `make iso CONF_ASK=2500`
- **THEN** CONF_LO is 1.00

#### Scenario: Not a number
- **WHEN** the user runs `make iso CONF_ASK=0.8`
- **THEN** the kernel build fails with `RINGZERO_CONF_ASK / RINGZERO_ROUNDS: an integer (percent 0..100 / rounds 1..20)`

### Requirement: Data disk
`make disk` SHALL create build/disk.img as a whole-volume FAT32 of DISK_MB MiB (512 by default) labelled RINGZERO, and SHALL never overwrite an existing image.
Source: Makefile DISK_MB, LOCAL_DISK, target iso, target disk

#### Scenario: Existing disk
- **WHEN** build/disk.img exists and the user runs `make disk`
- **THEN** make prints `build/disk.img exists, not touching it`

### Requirement: WASI apps on the disk
`make wasm-apps` SHALL refuse while a guest has the disk open, and otherwise copy the built programs to /bin, CPython's library to /lib/python3.15 and tools/demo to /demo, replacing same-name files and keeping every other file.
Source: Makefile target disk, target wasm-apps

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** make prints `refusing: a guest has build/disk.img open`

### Requirement: RINGZERO_KV
The kernel build SHALL use an FP16 KV cache by default and an FP32 cache when RINGZERO_KV=f32, and the KV choice SHALL be part of the engine hash that keys the boot snapshot cache.
Source: kernel/build.rs main

#### Scenario: FP32 cache
- **WHEN** the kernel is built with RINGZERO_KV=f32
- **THEN** nasm runs without -DKV_F16 and the boot snapshot cache is rebuilt

### Requirement: Heap and program memory variables
The kernel SHALL read RINGZERO_HEAP_MIB (kernel heap, default 192 MiB), RINGZERO_WASM_MIB (WASI program memory, default 256, clamped to 16..2048) and RINGZERO_UPY_HEAP_MIB (MicroPython heap, default 8, clamped to 1..256) at build time.
Source: kernel/src/mem.rs init, HEAP_BYTES; kernel/src/wasm.rs init; kernel/src/upy.rs init; kernel/build.rs upy

#### Scenario: Default heap
- **WHEN** the kernel is built without RINGZERO_HEAP_MIB
- **THEN** the heap is 192 MiB

### Requirement: Wasmtime build switch
The kernel SHALL be built with the Cargo feature `wasmtime` unless `make` is given WASMTIME=0, SHALL embed the manifest file named by RINGZERO_CWASM (the Makefile passes CWASM_DIR/manifest.txt when it exists; none: no pinned modules) and SHALL size Wasmtime's code region from RINGZERO_CODE_MIB (default 192).
Source: Makefile WASMTIME, kernel; kernel/build.rs main; kernel/src/wt.rs MANIFEST, CODE_MIB

#### Scenario: ISO built before the apps
- **WHEN** `make iso` runs with no build/cwasm/manifest.txt
- **THEN** the boot log says `wt: Wasmtime 44.0.3 AOT, 0 pinned .cwasm` and every program runs on wasmi

### Requirement: Precompiled apps
`make cwasm` SHALL precompile every `$(WASM_DIR)/*.wasm`, `$(XCC_DIR)/root/bin/cc.wasm` and CWASM_EXTRA with tools/wtc into CWASM_DIR (default build/cwasm) and write CWASM_DIR/manifest.txt, one line `NAME WASM_SHA256 CWASM_SHA256` per program; `make wasm-apps` and `make xcc` SHALL run it and copy the .cwasm files to /var/lib/ringzero/cwasm on the disk.
Source: Makefile CWASM_DIR, cwasm, CWASM_DISK; tools/cwasm.sh; tools/wtc

#### Scenario: an app rebuilt
- **WHEN** build/wasm/lua.wasm is newer than build/cwasm/lua.cwasm and `make cwasm` runs
- **THEN** only lua.cwasm is compiled again and its manifest line carries the new hashes

### Requirement: Beta build
`make beta` SHALL build a fresh data disk with the apps in build/beta first (T190: the kernels pin its .cwasm files), then ringzero-beta-2b-q8.iso and ringzero-beta-4b-q4.iso, both with the goal judge JUDGE, and write SHA256SUMS; SOURCE_DATE_EPOCH SHALL default to the last commit time so two runs on the same tree give the same bytes.
Source: Makefile target beta

#### Scenario: Checksums
- **WHEN** `make beta` finishes
- **THEN** build/beta/SHA256SUMS lists the two ISOs and disk.img

### Requirement: Beta models
`make beta` SHALL take the 2B edition's agent from BETA_2B (default models/systemist-2b-q8_0-v3.asmbin) and the 4B edition's from BETA_4B (default models/systemist-4b-q4_0mlp-v4.asmbin), and SHALL refuse to start, building nothing, when BETA_2B, BETA_4B or JUDGE does not exist.
Source: Makefile target beta, BETA_2B, BETA_4B

#### Scenario: Missing model file
- **WHEN** the user runs `make beta` without models/systemist-2b-q8_0-v3.asmbin
- **THEN** it prints `beta: missing models/systemist-2b-q8_0-v3.asmbin` and stops before building

### Requirement: VNC_PASS
`make run-remote` SHALL protect its VNC framebuffer with the password VNC_PASS, default `ringzero`.
Source: Makefile VNC_PASS, target run-remote

#### Scenario: Default password
- **WHEN** the user runs `make run-remote` without VNC_PASS and connects a VNC client to port 5901
- **THEN** the client asks for a password and `ringzero` opens the framebuffer

### Requirement: Build variables rebuild the kernel
kernel/build.rs SHALL declare rerun-if-env-changed for every RINGZERO_* variable the kernel reads at build time (KV, EDITION, MANVEC, CONF_ASK, ROUNDS, HEAP_MIB, WASM_MIB, UPY_HEAP_MIB, CWASM, CODE_MIB), so changing one of them alone rebuilds the kernel.
Source: kernel/build.rs main, upy

#### Scenario: Heap changed alone
- **WHEN** only RINGZERO_HEAP_MIB changes between two builds
- **THEN** cargo reruns the build script and compiles the kernel again

### Requirement: ROUNDS
`ROUNDS` SHALL set, through RINGZERO_ROUNDS, the default tool rounds per question: an integer clamped to 1..20, 10 when unset or empty; a value with a character that is not a digit SHALL fail the kernel build. A change of the value SHALL rebuild the kernel. `!set rounds` changes it at run time.
Source: Makefile target kernel; kernel/src/agent.rs ROUNDS, env_num; kernel/build.rs main

#### Scenario: Default
- **WHEN** the user runs `make iso`
- **THEN** the agent allows 10 tool rounds per question

#### Scenario: Clamp
- **WHEN** the user runs `make iso ROUNDS=0`
- **THEN** the agent allows 1 tool round per question

### Requirement: LAYOUT_STOP
`LAYOUT_STOP` SHALL set, through RINGZERO_LAYOUT_STOP, a crash test build: the migration of an old disk halts the machine after its Nth step (a verified copy, the commit marker, a removal), logging `layout: crash test build: halting after migration step N`; unset or empty means never. A change of the value SHALL rebuild the kernel.
Source: Makefile target kernel; kernel/src/layout.rs STOP, halt_at; kernel/build.rs main

#### Scenario: Stop after the commit
- **WHEN** an ISO built with `make iso LAYOUT_STOP=5` boots a 0.1 disk with four stores
- **THEN** it copies the four stores, writes the commit marker and halts before removing any source

### Requirement: JUDGE
`JUDGE` SHALL name the goal judge file, default models/decider-0.8b-judge-q8_0-v3.asmbin (the T103 tune of decider-0.8b exported with tools/export_weights.py, not in the repository); when the file exists `make iso` SHALL copy it into the ISO as boot/judge.asmbin and add it as a third module (module_string judge) to the ISO's limine.conf; when it does not exist the ISO has no judge.
Source: Makefile JUDGE, target iso; kernel/src/main.rs

#### Scenario: No judge file
- **WHEN** the user runs `make iso` without models/decider-0.8b-judge-q8_0-v3.asmbin
- **THEN** the ISO boots with the agent model and the embedder only, and `!set judge on` says no judge model is loaded

### Requirement: FAULTTEST
`FAULTTEST=1` SHALL build a test kernel (RINGZERO_FAULTTEST) whose shell takes `!fault KIND` with KIND one of pf, de, ud, gp, panic, stack, runstack or locks, each triggering that fault; without it the command SHALL not exist (`unknown command`).
Source: Makefile FAULTTEST, target kernel; kernel/src/fault.rs TEST; kernel/src/shell.rs

#### Scenario: Normal build
- **WHEN** the user types `!fault pf` on an ISO built without FAULTTEST
- **THEN** the shell answers that the command is unknown

### Requirement: C compiler on the disk
`make xcc` SHALL refuse while a guest has the disk open, and otherwise reset XCC to the commit pinned in tools/xcc.sh, apply tools/xcc/libc.patch to its libc, build it from clean (wcc natively, then cc.wasm and XCC's libc with wcc) and copy cc.wasm to /bin, the headers to /usr/include, wcrt0.a and wlibc.a to /usr/lib and XCC's license to /usr/share/licenses/xcc, replacing same-name files and keeping every other file.
Source: Makefile target xcc; tools/xcc.sh; tools/xcc/libc.patch

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** `make xcc` prints `refusing: a guest has build/disk.img open`

#### Scenario: Patched libc
- **WHEN** `make xcc` has run
- **THEN** XCC's tree in XCC_DIR/src differs from the pinned commit only by tools/xcc/libc.patch, and wlibc.a's malloc is the size-class allocator

### Requirement: Lua sources on the disk
`make lua-src` SHALL refuse while a guest has the disk open, and otherwise fetch Lua and its test suite at the version and sha256 pinned in tools/lua.sh, apply tools/lua/lua-5.4.8-wcc.patch, and copy the sources, tools/lua/rz, the test files, check.lua and repl.txt to /usr/src/lua on the disk, and write the ringzero build commands to LUA_DIR/cmds.txt.
Source: Makefile target lua-src; tools/lua.sh

#### Scenario: Guest running
- **WHEN** a guest has build/disk.img open
- **THEN** `make lua-src` prints `refusing: a guest has build/disk.img open`

### Requirement: Experimental GPU build
`make iso GPU=1` SHALL build the kernel with the Cargo feature `gpu`, which adds upstream llm.asm's NVIDIA GA10x driver and Qwen3.5 GPU engine and boots them from the gsp.bin and model.gguf modules; without GPU=1 none of it SHALL be compiled. Without a card, the firmware or the GGUF module the kernel SHALL log why and run on the CPU engine.
Source: Makefile GPU, GPU_FEATURES; kernel/src/gpu.rs init

#### Scenario: GPU=1 kernel without the firmware module
- **WHEN** a GPU=1 kernel boots with an NVIDIA card and no gsp.bin module
- **THEN** the log has a `gpu: no gsp.bin module` line and the system runs on the CPU engine

### Requirement: GPU engine switch
In a GPU=1 build, /sys/module/nvidia/parameters/enable SHALL be N at boot and SHALL accept Y only when the GPU engine is ready. With Y, /gen, the bench and the agent context SHALL run on the GPU engine; an engine failure SHALL hand the step to the CPU engine and set the switch back to N.
Source: kernel/src/gpu.rs param_write, ctx_forward, fail; kernel/src/llm.rs fwd

#### Scenario: Switch without an engine
- **WHEN** a GPU=1 kernel runs without a ready GPU engine and the user types `!write /sys/module/nvidia/parameters/enable Y`
- **THEN** the write fails with `no GPU engine (see /proc/driver/nvidia/information)`
