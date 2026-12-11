# Roadmap

Generated from the mycelium plan (`myc list --all`), 2026-12-11.

```text

📋 Tasks (Tree View)
✓ 🔴 SECURITY issue #4: agent-run programs change data without y/N (prompt injection) + special tokens from tool output
✓ 🟠 T141 2B release checks (sealed split, general chat)
○ 🟠 T140 4B targeted data fix + retrain
○ 🟠 T137 big-corpus FT 2B then 4B (0.1.2 set + TRAIN v3)
✓ 🟠 TRAIN v3: ~36k verified systemist records (DATASET_SCAN pipeline)
│   └── ✓ 🟠 Systemist data round: near-miss declines and no-call variants (with SFT control)
✓ 🟠 write_file over an existing file: read-before-overwrite guard (edits wipe files)
✓ 🟠 Structured tool outcome instead of 'NOT RUN'/'error' text sniffing (issue #2)
✓ 🟠 Memory: index-time question keys + Instruct query prefix + BM25 RRF
✓ 🟠 Multi-step end-to-end task benchmark, judged on the final disk state
│   ├── ✓ 🟠 Systemist v2: on-policy data from eval failures (chained, ask_user, unasked writes), retrain 2B and 4B
│   │   └── T128: Systemist data round: near-miss declines and no-call variants (with SFT control) (circular)
│   └── ✓ 🟠 Spike: gate before the turn + intent field + nullable args (no retrain)
✓ 🟠 Settings survive an upgrade (persist !set values as a file)
✓ 🟠 Memory recall: LLM rerank of the top-k embedder hits (spike)
✓ 🟠 Prepare the 0.1.2 release package (no publishing)
✓ 🟠 Sealed test (EVAL v2 test split, 722) for 0.1.2: stock vs systemist, 2B and 4B
│   └── ✓ 🟢 Systemist outside ringzero: public tool-calling benchmark, stock vs systemist (2B, 4B)
✓ 🟠 2B systemist: fix the chained regression (7 to 5 of 9 fast) before 0.1.2
✓ 🟠 LoRA 4B systemist: tool-call fine-tune of Qwen3.5-4B (q4) for the 0.1.2 release
✓ 🟢 T76a GraphicServer core: surfaces, damage compositing, console as center panel
│   ├── ✓ 🟢 T76b GraphicServer clients: /dev/gs command stream, sysmon, events/net, file browser panels
│   └── ✓ 🟢 T76c GraphicServer input and app tabs: PS/2 mouse, focus, clicks, WASI apps as center tabs
│       ├── ○ 🔵 GraphicServer: dock a small WASI app into a side slot instead of a system panel [E3]
│       └── ○ 🔵 GraphicServer: agent tool open_app and /proc/gs/apps in the agent's view [E3]
✓ 🟢 T139 tokenizer 8192-byte cap check (upstream #111)
✓ 🟢 T138 port upstream llm.asm #107 kv-prefetch
✓ 🟢 Port upstream llm.asm prefill/SMP/COM1 changes (Dec 2)
✓ 🟢 Refactor ringzero .asmbin v4 (Qwen3.5 Q4) into upstream v3 + Q4 flags
│   └── ○ 🔵 Compare upstream Q4_K (#64) against our q4_0mlp on the 4B
✓ 🟢 Eval PR #1 typed program tools: built-in calls with 0 vs 3 manifests installed
✓ 🔴 Release fixes from the user's manual test [E1]
│   └── ✓ 🔴 Beta release (today, 2026-11-27) [E1]
│       ├── ✓ 🟢 After the beta: tell llm.asm and ProbeLogits authors about ringzero [E1]
│       ├── ✓ 🟠 C compiler on ringzero: XCC (wcc) fully supported [E1]
│       ├── ✓ 🟠 Unix compatibility layer (design principle) [E1]
│       └── ✓ 🟢 Release cadence: post-beta updates, then weekly [E1]
✓ 🔴 M0 scaffold: Limine boot + Rust hello [E1]
│   └── ✓ 🔴 M1 engine in ring 0 [E1]
│       └── ✓ 🟠 M2 console and shell with @ agent prefix [E1]
│           └── ✓ 🟠 M3 agent loop and system tools [E1]
│               ├── ✓ 🟠 M4 storage and filesystem tools [E1]
│               │   ├── ○ 🟢 M6 real PC [E1]
│               │   └── ✓ 🟠 M4.5 agentd: deterministic context and memory subsystem [E1]
│               │       ├── ✓ 🟠 M4.8 base: batched prefill in the engine [E1]
│               │       │   ├── ✓ 🟠 M4.8a Multi-mind batched decode [E1]
│               │       │   │   └── ○ 🔵 Quorum check on risky tool calls via batched forks [E1]
│               │       │   ├── ✓ 🟠 M4.8b Speculative decoding by prompt lookup [E1]
│               │       │   │   └── ✓ 🟠 Beta release gate [E1]
│               │       │   │       ├── T37: After the beta: tell llm.asm and ProbeLogits authors about ringzero (circular)
│               │       │   │       ├── ○ 🟢 Decode bandwidth A/B: vCPU count, lm_head bytes [E1]
│               │       │   │       │   └── ○ 🟢 MTP draft only in tool-call rounds [E1] [blocked by T44]
│               │       │   │       ├── ✓ 🟠 MTP draft head: Qwen3.5-4B's own multi-token prediction layer [E1]
│               │       │   │       ├── ✓ 🟢 Decision model (user note, post-beta) [E1]
│               │       │   │       ├── ○ 🟢 Engine kernels for other model architectures (e.g. Gemma) [E1]
│               │       │   │       └── T51: Beta release (today, 2026-11-27) (circular)
│               │       │   └── ✓ 🟠 M4.8c Precomputed document states [E1]
│               │       ├── ✓ 🟠 M4.7b Hibernate the agent: snapshots to disk [E1]
│               │       ├── ✓ 🟠 Kernel event bus to the agent (deterministic perimeter) [E1]
│               │       ├── ✓ 🟠 Built-in OS manual in memory [E1]
│               │       │   ├── T34: Beta release gate (circular)
│               │       │   └── ✓ 🟢 Manual vectors baked into the kernel binary (build flag, default on) [E1]
│               │       │       ├── T34: Beta release gate (circular)
│               │       │       └── ✓ 🟠 Grammar as a speculative draft source [E1]
│               │       │           ├── ✓ 🟢 Uncertainty-aware agent [E1]
│               │       │           │   └── T34: Beta release gate (circular)
│               │       │           └── T34: Beta release gate (circular)
│               │       ├── ○ 🟢 Deterministic replay as audit log [E1]
│               │       └── ✓ 🟢 M4.7a Constrained decoding for tool calls [E1]
│               └── ✓ 🟢 M5 Code execution: MicroPython freestanding [E1]
│                   └── ✓ 🟢 M5b WASI runtime [E1]
│                       └── ✓ 🟢 M8 Demo apps on ringzero (Python + WASM) [E1]
│                           └── T34: Beta release gate (circular)
✓ 🟠 Shell pipes and redirects between wasm programs [E1]
│   └── ✓ 🟠 0.2.0 pre-release fixes: F35 F40 F41 [E1]
│       └── ○ 🟢 XCC block after sbase: F46 F48 F49 F50 F34 [E1]
✓ 🟠 sbase built with XCC as /bin tools [E1]
✓ 🟠 XCC 1: host spike, cc.wasm built and compiling hello.c under wasmtime [E1]
│   └── ✓ 🟠 XCC 2: cc.wasm on ringzero, WASI gaps closed, XCC wasm tests pass on the OS [E1]
│       ├── ✓ 🟠 XCC 3: Lua as the first real app, built on ringzero with cc.wasm [E1]
│       │   └── ✓ 🟠 Systemist knows XCC: compile/run routines as agent tools, training records, manual [E1]
│       │       └── ✓ 🟠 WASM speed stage 0: baseline benchmark, wasmi config, XCC libc allocator + preprocessor [E1]
│       │           └── ✓ 🟠 WASM speed stage 1: Wasmtime no_std with host-precompiled .cwasm for shipped /bin apps (incl. cc.wasm), wasmi kept for on-OS builds [E1]
│       │               └── ✓ 🟠 Docs pass after WASM stage 1: everything updated (README, INFO, MANUAL + vectors, site, specs, CHANGELOG, skills) [E1]
│       │                   └── ✓ 🟠 Release 0.2.0 (apps-themed name): prepare and ship when WASM stage 1 is fully in [E1]
│       └── T187: Systemist knows XCC: compile/run routines as agent tools, training records, manual (circular)
✓ 🟠 Release 0.1.3 Think Twice [E1]
✓ 🟠 Kernel page fault on binary tool output + unfinished write_file (found by T99) [E1]
✓ 🟠 Goal-check judge spike: decider-0.8b vs 4B self-check on EVAL v2 turns (T49 use case) [E1]
✓ 🟠 LoRA pilot on the 2B q8 with TRAIN v2.1 (T68 step 4d) [E1]
│   └── ✓ 🟢 GRPO on the 2B tool-call LoRA with the in-OS verifier as reward [E1]
✓ 🟠 Grammar constraints for deterministic tool-call classes (T68 step 4c) [E1]
✓ 🟠 EVAL v2 label cleanup (T68 step 4a) [E1]
│   └── ✓ 🟠 Fast baseline on EVAL v2, 4B q4 and 2B q8 in-OS (T68 step 4b) [E1]
✓ 🟠 Tool-call dataset v2: large sealed eval + LoRA-ready training set (4B/2B) [E1]
✓ 🟠 Tool-call fix: exact args lost on the 4B ('from /bin' wording, T93 follow-up) [E1]
✓ 🟠 Tool-call fixes round 2: 2B python routing and declined-y/N honesty (T68 step 3) [E1]
│   └── ✓ 🟠 Tool calling to 99% (goal) [E1]
✓ 🟠 Tool-call fixes round 1: prompt and tool descriptions (T68 step 2) [E1]
│   └── T68: Tool calling to 99% (goal) (circular)
✓ 🟠 Tool-call eval set 300+ and in-OS baseline (T68 step 1) [E1]
│   └── T68: Tool calling to 99% (goal) (circular)
✓ 🟠 Evaluate NeoHorse-1-4B and QwenPaw-Flash-4B (Q4) [E1]
✓ 🟠 Fixes found by the OpenSpec baseline (before release) [E1]
│   └── T51: Beta release (today, 2026-11-27) (circular)
✓ 🟠 GitHub Pages site from the branding kit [E1]
✓ 🟠 Branding: boot banner overhaul, logo palette, VNC password ringzero [E1]
│   ├── T34: Beta release gate (circular)
│   ├── ✓ 🟠 Shell colors by role (serial + framebuffer), !set color [E1]
│   │   ├── T34: Beta release gate (circular)
│   │   └── T51: Beta release (today, 2026-11-27) (circular)
│   └── T51: Beta release (today, 2026-11-27) (circular)
✓ 🟠 agentd memory slot relevance fix (before beta) [E1]
│   └── T34: Beta release gate (circular)
✓ 🟠 Compaction recall [E1]
✓ 🟠 State snapshots: design (killer feature) [E1]
✓ 🟠 M2.5 shell UX + 32k FP16 context + native context management [E1]
│   ├── ✓ 🟠 Snapshots v1: undo/redo, retry, auto-checkpoints, branches [E1]
│   │   └── ✓ 🟠 Embedder in kernel: Qwen3-Embedding-0.6B next to Qwen3.5-2B [E1]
│   │       └── T12: M4.5 agentd: deterministic context and memory subsystem (circular)
│   └── ✓ 🟢 Rename aios to ringzero [E1]
✓ 🟢 Boot TSC calibration: check against upstream llm.asm PR #208 [E1]
│   └── T197: 0.2.0 pre-release fixes: F35 F40 F41 (circular)
✓ 🟢 Measure the shipped 4B on the TASKBENCH C tasks [E1]
✓ 🟢 Study: faster WASI apps (wasmtime no_std AOT vs native ELF ring 3 vs in-kernel JIT) [E1]
✓ 🟢 Skill: cross-compile and ship a prebuilt WASI app for ringzero [E1]
✓ 🟢 End-of-turn outcome metric for EVAL v2 (score the turn, not only the first call), then judge on/off by outcome [E1]
✓ 🟢 Goal-judge hint: 'ask the user' when the decider picks only-asked/answered or the request lacks info [E1]
│   └── ✓ 🔵 Few-shot edge-case examples in the system prompt (ask_user, no-call, files_rm) [E1]
✓ 🟢 Crash census: how often and where ringzero faults (input for a fault-triage policy) [E1]
│   └── ✓ 🔵 Deterministic 3-action fault triage in the kernel (kill-and-report / pass / dump-and-halt) [E1]
✓ 🟢 Goal-judge retry loop in the kernel: tuned decider-0.8b + agent loop with safeguards [E1]
✓ 🟢 Port upstream llm.asm perf changes (AVX2 transpose #18, CPU auto-detect + adaptive spin/yield barriers #9/#10/#38) [E1]
✓ 🟢 Goal-judge threshold calibration on fresh in-OS traces (T103 follow-up) [E1]
✓ 🟢 Goal-judge v2: judge sees only request + executed calls/results, no final answer (T101 follow-up) [E1]
│   └── ✓ 🟢 Fine-tune decider-0.8b as ringzero goal judge (after T102) [E1]
✓ 🟢 Memory systems survey: pick a design for agentd [E1]
│   └── ✓ 🟢 Decide the memory design (from T66) [E2]
✓ 🟢 Agent-specific fine-tunes <= 4B (eval) [E1]
✓ 🟢 Reranker over the embedder's recall (spike) [E1]
○ 🟢 4B extra streams vs snapshot pool [E1]
✓ 🟢 Guard manual section size in surfaces_check [E1]
○ 🟢 Decision-model second opinion on low-margin calls (host prototype) [E1]
○ 🟢 T55 follow-ups: 2**100 first call, 2B drivers answer [E1]
○ 🟢 Type-ahead prefill: prefill while the user types [E1]
○ 🟢 Interruptible between layers [E1]
○ 🟢 Tools as capabilities in ring 3 [E1]
✓ 🟢 Spike: embedding model in kernel (Qwen3-Embedding-0.6B) [E1]
│   └── T16: Embedder in kernel: Qwen3-Embedding-0.6B next to Qwen3.5-2B (circular)
✓ 🟢 Spike: 2B tool-calling reliability on Linux [E1]
│   └── T4: M3 agent loop and system tools (circular)
○ 🔵 Tiny in-kernel exfil guard (recurrent INT8 decision model, idea from upstream 05-ebpf-jev) [E1]
✓ 🔵 Neuron-steering spike: Qwen3.5-4B L14 N8949 +1, L13 N7956 -1 ('evil qwen') [E1]
○ 🔵 Boot-time model pick by usable RAM (2B or 4B) [E1]
○ 🔵 Live logit view on the framebuffer [E1]
○ 🔵 Shareable mind-state files [E1]
○ 🔵 Spike: zero-shot Safe/Dangerous probe on Qwen3.5-4B [E1]
○ 🔵 Native ELF in ring 3 (only if needed) [E1]
○ 🔵 Console: VNC-friendly scrolling [E1]
✓ 🔵 M7 Q4 weights for Qwen3.5-4B [E1]
│   └── T34: Beta release gate (circular)
✓ 🟠 Multi-hop candidate budget (host experiment) [E2]
✓ 🟠 Kernel port: memory design A (dated index, supersession, file over pointer, hub penalty, raw-cosine floor) [E2]
✓ 🟠 Memory eval set: 250+ queries [E2]
│   ├── ✓ 🟠 Host test: design A (kernel rules) + B offline (write-time enrichment) [E2]
│   │   └── T67: Decide the memory design (from T66) (circular)
│   └── ✓ 🟢 Host test: design C (kernel-validated wiki written by the 2B) [E2]
│       └── T67: Decide the memory design (from T66) (circular)
✓ 🟢 Embedder fine-tune: training run + gate (user go) [E2]
✓ 🟢 Embedder fine-tune for recall: scaffold + data (training later) [E2]
○ 🔵 Embedder fine-tune run 2: cleaner data v3 + general pairs, stay close to base [E2]
○ 🔵 Implement a real browser [E3]
○ 🔵 USB input for real PCs: xHCI + HID (keyboard, mouse) [E3]
✓ 🔵 GUI spike: /dev/fb0 + /dev/input/mice + a WASI window with the agent chat (QEMU) [E3]
│   └── ○ 🔵 GUI basic desktop: windows, file manager, editor, /proc gauges [E3]
✓ 🔵 ARM engine: batched prefill, tokenizer, sampler, CPU feature checks, Android build and phone run [E4]
✓ 🔵 ARM spike: NEON Q4_0/Q8_0 matmul, then a full 2B forward on Apple Silicon [E4]
○ 🔵 SME kernels for prefill/batches (M4-class hardware) [E5]
○ 🔵 ARM forward pass in assembly (transformer.asm equivalent), orchestration out of C [E5]
○ 🔵 Apple Silicon decode speed: P/E core row chunks, fewer barriers, prefetch (goal 50+ tok/s 2B Q8 on M1) [E5]
○ 🔵 ARM core: runtime CPU feature check (dotprod) on macOS and Linux [E5]
│   ├── ○ 🔵 Android: NDK build, run test_matmul and rzfwd on a phone, mmap 1.3/3.4 GB models [E6] [blocked by T83, T84, T85]
│   ├── ○ 🔵 Android: big.LITTLE threading and pinning, non-dotprod fallback (smull/sadalp) for older cores [E6] [blocked by T83, T84, T85]
│   └── ○ 🔵 Android: i8mm batch kernel (smmla) for prefill and multi-stream [E6] [blocked by T83, T84, T85]
○ 🔵 ARM core: tokenizer (BPE, chat template) and top-p sampler, no x86 tool needed [E5]
│   ├── T89: Android: NDK build, run test_matmul and rzfwd on a phone, mmap 1.3/3.4 GB models (circular)
│   ├── T90: Android: big.LITTLE threading and pinning, non-dotprod fallback (smull/sadalp) for older cores (circular)
│   └── T91: Android: i8mm batch kernel (smmla) for prefill and multi-stream (circular)
○ 🔵 ARM core: batched prefill (prefill.asm, matmul_q8_0_batch_range), bit exact vs x86 [E5]
│   ├── T89: Android: NDK build, run test_matmul and rzfwd on a phone, mmap 1.3/3.4 GB models (circular)
│   ├── T90: Android: big.LITTLE threading and pinning, non-dotprod fallback (smull/sadalp) for older cores (circular)
│   └── T91: Android: i8mm batch kernel (smmla) for prefill and multi-stream (circular)
✓ 🟢 Jetson spike: arm/ engine on the Xavier NX + bare-metal boot feasibility [E7]
○ 🔵 Jetson bare-metal: parked (stage 0 QEMU test, then USB boot) [E7]
✓ 🟠 Phase 1: virtio-net, smoltcp, DHCP, net core; ip addr, ping, /proc/net/dev, /sys/class/net [E8]
│   └── ✓ 🟠 Phase 2: DNS, TCP, HTTP/1.1 client: curl http, curl -o [E8]
│       ├── ✓ 🟠 Phase 3: TLS (rustls no_std), curl https [E8]
│       └── ✓ 🟠 Phase 4: sockets for WASI programs and MicroPython (/dev/tcp style) [E8]
✓ 🟢 Re-vendor upstream llm.asm #153 thread pool, #137+#134 AVX-512 prefill [E8]
○ 🟢 E8 risks: y/N before data leaves the machine (POST, socket writes by agent runs) [E8]
○ 🟢 E8 risks: network text counts as read text for the turn gate (taint) [E8]
○ 🟢 E8 risks: agent network tools + systemist training records [E8]
✓ 🟠 Check AVX-512 (avx512f, avx512_vnni, avx512bw) on every fleet host [E9]
│   └── ✓ 🟠 Try upstream #134 + #137: single float step per block, AVX-512 VNNI prefill [E9]
│       └── ✓ 🟢 Decide and merge the E9 winners, docs and credits [E9]
✓ 🟠 Bench baseline: prefill and decode tok/s, 2B q8 and 4B q4, on a quiet fleet host [E9]
│   ├── ✓ 🟠 Try upstream #153: dynamic-chunk thread pool + latch fix [E9]
│   │   └── T156: Decide and merge the E9 winners, docs and credits (circular)
│   └── T155: Try upstream #134 + #137: single float step per block, AVX-512 VNNI prefill (circular)
○ 🟢 Port upstream #171 Q8 -128 weight-edge tests to ringzero's Q8/Q4 kernels [E9]
○ 🟢 Pick a test machine and boot the ISO on it (USB stick, BIOS and UEFI) [E10]
│   ├── ○ 🟢 USB keyboard: xHCI + HID boot keyboard (upstream #94, #119) [E10] [blocked by T157]
│   └── ○ 🟢 Disk on metal: NVMe or AHCI driver (not in upstream, from scratch) [E10] [blocked by T157]
○ 🟢 E8: real NIC drivers (upstream e1000, RTL8168, I219) [E10]
○ 🔵 topology-aware placement [E10]
○ 🔵 MT bare-metal thread counts [E10]
○ 🔵 cpupm: real MHz (APERF/MPERF), turbo, HWP, EIST (upstream 02-baremetal-os/cpupm.asm) [E10]
○ 🟢 Q4_K matmul kernel for the Qwen3.5 per-slot format (upstream #64 matmul_q4k_range) [E11]
│   └── ○ 🟢 imatrix collection and Q4_K export for the 4B systemist [E11] [blocked by T161]
│       └── ○ 🟢 In-OS eval: Q4_K 4B vs Q4_0 4B (dev fast/hand, TASKBENCH, KLD) [E11] [blocked by T162]
✓ 🟠 GPU A2: agent and chat on the GPU engine (state save/restore or re-prefill) [E12]
✓ 🟠 GPU A0: upstream nvidia-ga10x ISO go/no-go on the 3080 Mobile [E12]
│   └── ✓ 🟠 GPU A1: port nvidia_ga10x into ringzero, full forward on GPU for the 2B [E12]
│       └── ○ 🟢 GPU B: RTX 4060 (Ada) from upstream PR #122, fixed for AD107 [E12]
│           └── ✓ 🟠 GPU release variants: GPU per target gen and/or autodetect, NoGPU with CPU autodetect or CPU-type flag [E12] [blocked by T167]
○ 🟢 Evaluate upstream #141 sm86 prefill for the GPU port [E12]
✓ 🟠 MT1: core partition with per-phase policy (prefill vs decode thread count, parked rest) [E13]
│   └── ✓ 🟠 MT2: generic job kind on the worker pool (fn pointer over a range) [E13]
✓ 🟢 embedder batched prefill [E13]
✓ 🟢 MT3 assessment: CPU work during GPU decode (background stream, net, embedder on APs) [E13]
✓ 🟢 MT5: core topology (CPUID 0x1F/0xB, x2APIC ids, SMT siblings, P/E cores) for job placement [E13]

ℹ️ 199 task(s) shown
```
