# T107: upstream llm.asm perf changes of 2026-11-29, ported where they apply

Branch `t107-perfport`. Upstream (alesha-pro/llm.asm) merged two engine performance changes on 2026-11-29: PR #18
(AVX2 transpose, merge d43efc6) and commit 66c4ed5 ("Fix #9, #10, #38: auto-detect CPUs and adaptive spin/yield
barriers"). This note maps each one onto ringzero, says what was ported, and measures the in-OS effect.

Result in short:

- **x86 kernel: no code change.** Both upstream changes target Linux userspace (`sched_getaffinity`,
  `sched_yield`, a training-only transpose). ringzero already has their bare-metal equivalents: it uses every
  core Limine starts, and its workers already spin for a bounded window and then sleep in `hlt` (`!park`).
- **The problem upstream fixed does show up in ringzero, but only in a VM.** With 8 vCPUs under a 600% CPU quota,
  letting the workers park during a generation (`!park 50`, a setting that already exists) beats the default
  spin: 2B q8 prefill +3.7%, decode +6.5%; 4B q4 prefill +8.1%, decode +5.8%. The state hashes are identical in
  every configuration. Changing the default is a follow-up (below), because it was not measured on real hardware.
- **arm/ (Linux userspace pool): ported.** The caller's wait in `rz_pool_run` now yields after 2000 spins (#10),
  and `rzfwd` without `-t` uses the online CPUs minus one instead of a fixed 8 (#9, #38). Bit-exact (same logits
  sha256 as T104). On the Jetson with 3 competing busy threads, decode goes from 1.77 to 2.36 tok/s (+33%).

## Change by change

| Upstream change | What it does upstream | ringzero equivalent | Verdict |
|---|---|---|---|
| PR #18 AVX2 transpose (d43efc6) | vectorizes `tp_transpose_f32` in `03-minigpt-train/sgemm.asm` (8x8 in-register transpose) | none: ringzero has no trainer and no transpose (`rg transpose engine arm kernel/src` is empty) | n/a |
| #9 auto-detect CPUs (66c4ed5, `sys_detect_cpus`) | default thread count from `sched_getaffinity` instead of a fixed 32 | x86: `smp::start` releases every CPU of the Limine MP response and sets the thread count to all online cores (`!cores N` overrides). arm/: `rzfwd` defaulted to 8 threads | x86: already covered. arm/: **applied** (`rz_ncpu`) |
| #38 headroom (auto = CPUs - 1) | leaves one CPU to the OS so a spinning pool never takes every core | x86: no other process exists on bare metal, every core is the engine's. arm/: runs under Linux | x86: n/a. arm/: **applied** (same rule) |
| #10 adaptive spin/yield barriers | the main thread's wait for the workers spins a bounded count, then `sched_yield`; after 8 yields it latches a "contended" mode with short spins | x86: workers spin for `tp_park_tsc` (1 ms) and then `hlt` until a wake IPI, but only between requests by default (`Park::Idle`); `!park <us>` parks during a generation too. The BSP wait in `tp_matmul_q8_0` is an unbounded `pause` loop, which is right on dedicated cores (there is nothing to yield to; in KVM, pause-loop exiting already yields the vCPU). arm/: the workers yielded already, the caller's wait did not | x86: **adapt**: measured with the existing `!park` setting, default change not applied (follow-up). arm/: **applied** (the caller's wait yields like the workers) |
| 9c13f6b clamp `-n` to the generated-token buffer | fixes a write past `CTX_BUF_GEN` with `-n` above 8192 | `llm.rs` already clamps: `o.max_tok.min(MAX_GEN_TOKENS)` | already covered |
| other merges of the day (#14, #15, #17, #21, #30, #31, #32, #33, #35, #37, #40, 8a12dad, 47808f6) | docs, CI, training-shape checks, macOS toolchain lookup, boot banner, `/reboot`, VGA margins | not engine kernels | ignored (out of scope) |

## Parity

- **x86 kernel**: no source change, so the kernel is the same and M7 parity holds trivially. The in-OS runs below
  also show that parking does not change the numbers: the `/prefill` state hash (KV + DeltaNet state and logits
  FNV after the 1915-token boot prefix) is the same for cores 8, 7, 6 and for `!park 50`: 2B q8
  `0xe1e7c9dc942d4d1d` / `0x20b67960b4a20e12`, 4B q4 `0x17c03bee964a1993` / `0xde98ecc1fa1f10e1`. The 2B boot
  self-test passes (golden ids match).
- **arm/**: the pool change does not touch the row split, only how the caller waits. On the Jetson (NODOT build,
  6 threads) `test_matmul` is bit exact against `ref.c` for both the old and the new pool, and the logits of the
  512 M7 prompt positions of the 2B Q4 hash to `f1a3212a720d3470...6030fe508757cf6d5`, the same sha256 as the T104
  x86 reference. KLD 0, top-1 100%.

## In-OS speed (x86)

Host: the second VM box (a 12-vCPU KVM guest on a laptop CPU; QEMU nested), through `fleet run`, so the VM ran
under the host's 600% CPU quota with `-smp 8`: the same shape as upstream #10/#38 (more spinning threads than
CPU time). Same ISO for every row (built from a tree whose `engine/`, `smp.rs`, `llm.rs` and `multi.rs` are
byte-identical to this branch's base), BIOS boot, settings changed at the prompt between runs. `/bench`: decode
of 64 tokens after the 25-token bench prompt. `/prefill`: the 1915-token boot prefix, batched (block 32, AVX2).
Median of 3 runs, tok/s.

| Model | Configuration | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| 2B q8 | cores 8, spin (default) | 92.37 | 10.53 |
| 2B q8 | cores 7 | 82.73 | 10.91 |
| 2B q8 | cores 6 | 74.73 | 11.62 |
| 2B q8 | cores 8, `!park 50` | **95.76** | 11.21 |
| 4B q4 (boot 1) | cores 8, spin (default) | 67.06 | 12.36 |
| 4B q4 (boot 1) | cores 7 | 60.68 | 12.79 |
| 4B q4 (boot 1) | cores 6 | 57.14 | 13.53 |
| 4B q4 (boot 1) | cores 8, `!park 50` (cut by the 900 s boot test limit: 1 prefill, 2 decode runs) | 75.77 | 13.00 |
| 4B q4 (boot 2) | cores 8, spin (default) | 35.22 | 6.26 |
| 4B q4 (boot 2) | cores 8, `!park 50` | **38.09** | **6.62** |

The second 4B boot ran at about half the speed of the first for every configuration (the VM box's own host was
busier); within a boot the runs are interleaved and comparable, across boots they are not.

What it shows:

- Fewer cores (the #38 recipe) helps decode in this VM (2B 10.53 to 11.62, 4B 12.36 to 13.53 at 6 cores) and
  hurts prefill (2B 92.37 to 74.73), because prefill has enough work per barrier to use every core.
- Parking during the generation keeps all 8 cores for prefill and still gets most of the decode gain: the idle
  vCPUs `hlt` (a VM exit that gives the CPU time back) instead of spinning it away against the quota. Against the
  spinning default: 2B prefill +3.7%, decode +6.5%; 4B (boot 2, all 3 runs) prefill +8.1%, decode +5.8%.
- before -> after for this branch: the x86 kernel did not change, so the default line is both.

## Follow-up (not done here)

Make in-generation parking the default when the kernel runs under a hypervisor (CPUID leaf 1, ECX bit 31), for
example `Park::Always(50)` in `smp::start`, and keep `Park::Idle` on bare metal. The open question is real
hardware: on dedicated cores a parked worker costs a wake IPI per barrier (about 120 barriers per token), which
was not measured here. It needs a build box run to build the ISO and one bare-metal measurement before the default
changes. The workaround today: `!park 50` at the prompt.

## arm/ speed (Jetson, Linux userspace)

`rzfwd MODEL t.ids -t 6 -g 65` on the 2B Q4 (36-token prompt token by token, then 64 greedy decode steps), NODOT
build, 6 cores. "load 3": three busy-loop shell processes on the same cores. Median of 3 runs, tok/s.

| Pool | Load | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|
| before (caller spins) | idle | 6.44 | 5.40 |
| after (caller yields) | idle | 6.44 | 5.14 |
| before | load 3 | 2.03 | 1.77 |
| after | load 3 | **2.81** | **2.36** |
| after, no `-t` (5 threads, the new default) | idle | 6.91 (1 run) | 5.63 (1 run) |

Idle, the two pools are within run-to-run noise (decode runs 5.37, 5.14, 4.28 against 5.40, 5.53, 5.33; the 4.28
is one slow run). Under load the yielding caller is 38% faster in prompt and 33% in decode.

## Files

| File | Change |
|---|---|
| `arm/pool.c` | the caller's wait yields after 2000 spins; `rz_ncpu()` = online CPUs - 1, clamped to 1..64 |
| `arm/rz.h`, `arm/rzfwd.c` | `rz_ncpu` declared; `rzfwd` default thread count from it |
| `docs/ARM_SPIKE.md` | threading paragraph updated |

No CHANGELOG row: the OS itself is unchanged (the arm/ engine is a development harness, not shipped).

## T136: attention head pairs (upstream llm.asm #90 / a656974), measured 2026-12-03

`tp_gqa_attn_pair` (engine/transformer.asm, used by decode and prefill) reads the cached K and V once per pair of
query heads that share a KV head. Before = merge base 64f308f, after = 9792a00, same models, Fedora (8 vCPU KVM,
`-cpu host`, nice 10, host shared), BIOS boot, `tools/boottest.py`. Two interleaved rounds per build, each boot
3 x `/prefill 32` (1915-token boot prefix, VNNI) and 3 x `/bench` (64-token decode): median of 6 samples, tok/s.
2B = base Qwen3.5-2B q8 (`make iso MODEL=2b QUANT=q8`); 4B = shipped systemist 4B q4 MLP, the old v4 file (both
builds are on main's loader, so they read v4; the T133 v3 form gives the same state hash).

| Model | vCPU | Prefill before | after | | Decode before | after | |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B q8 | 8 | 198.1 | 212.3 | +7.1% | 32.8 | 32.4 | -1.4% (noise; samples 31.4-34.2 both) |
| 4B q4 | 8 | 70.0 | 74.4 | +6.3% | 18.1 | 19.6 | +8.6% |
| 2B q8 | 16 (1 boot each) | 169.4 | 175.3 | +3.5% | 30.3 | 30.5 | +0.8% |

Parity, all identical before and after: `/prefill` state hash for block 1 and block 32 (2B `0xe1e7c9dc942d4d1d /
0x20b67960b4a20e12`, 4B `0x319bee4b6abda259 / 0x0e135b9d9ff0046d`); boot SELFTEST PASS (2B); `arm/ref/x86_logits`
(1 thread, token by token) logits sha256 2B q8 512 positions `ba9bc24c...89ec32` (= the T79 reference) and 4B q4
256 positions `19c57814...f6e0e9`. No 2B decode regression at 8 or 16 cores, so no core-count gate is needed on
this evidence.

## T138: KV prefetch (upstream llm.asm #107), measured 2026-12-04, NOT ported

#107 prefetches K/V rows through the block table because #70 split each head's KV into 32-token blocks and the
hardware prefetchers lose the stream at every block boundary. ringzero has no paged KV: `cache[l, kv_h, pos, hd]`
is contiguous per head (K rows 1 KiB apart for f32, 512 B for f16), so the K score loop is a plain stream and the
block-table half of #107 has nothing to fix. The Linux head-major mapping is the same idea (already our layout);
"batched prefill pairs heads" is already in via #90 (`tp_gqa_attn_pair`). The only analogue is the pair path's V
loop (`.p_vt`), which walks one 128 B column slice per pass at a head_dim stride; I prototyped a prefetch 16
positions ahead there (6 lines, no number changes) and measured it.

Fedora (8 and 16 vCPU KVM, nice 10, BIOS, `boottest.py`), before = main 6857f6c, after = + the prefetch, 3 rounds
interleaved at 8 vCPU (each boot 3 x `/prefill 32` of the 1915-token prefix, 3 x `/bench` 64-token decode:
median of 9 / 12), 1 round at 16 vCPU (median of 3 / 4). tok/s. 4B = systemist q4 MLP T133 v3 file.

| Model | vCPU | Prefill before | after | | Decode before | after | |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B q8 | 8 | 202.2 | 172.3 | -14.8% | 32.16 | 31.92 | -0.7% |
| 4B q4 | 8 | 64.8 | 71.3 | +10.0% | 18.32 | 19.05 | +4.0% |
| 2B q8 | 16 | 190.3 | 161.9 | -14.9% | 30.45 | 30.52 | +0.2% |
| 4B q4 | 16 | 60.1 | 61.5 | +2.3% | 17.77 | 18.02 | +1.4% |

Decode is inside run-to-run noise (2B samples 28.9-34.6 in both builds); 2B prefill is consistently about 15%
slower, 4B prefill moves the other way by an amount inside the 4B spread. No gain beyond noise, a 2B regression:
the change was dropped and not committed.

Parity (identical before and after, so the prefetch is numerically inert): `/prefill` state hash 2B
`0xe1e7c9dc942d4d1d / 0x20b67960b4a20e12`, 4B `0x319bee4b6abda259 / 0x0e135b9d9ff0046d` in all 24 boots; boot
SELFTEST PASS on 2B; `arm/ref/x86_logits` logits sha256 2B q8 512 positions `7f0823dc...` and 4B q4 256 positions
`d6545be4...`, equal for both builds.
