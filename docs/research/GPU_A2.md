# GPU A2 (T169): agent turns and chat on the GPU engine

Status: works on an RTX 3080 Laptop (GA104M) in a q35 + OVMF guest (2026-12-09). Builds on GPU A1
(`docs/research/GPU_A1.md`): same build (`make iso GPU=1 ...`), same engine, same switch.

## What changed

With `/sys/module/nvidia/parameters/enable` = Y, the agent context runs on the GPU engine: agent turns, tool rounds,
conversations, the end-of-turn close, compaction and summaries, consolidation on top of the current point, `/read`
of a document, snapshot restores (`/undo`, `/redo`, `/switch`, a new conversation). Any engine failure hands the
turn to the CPU engine in the middle of the step that failed, and the switch goes back to N.

## Design: re-prefill from the token history, no VRAM save/restore

The KV cache and the DeltaNet state live in VRAM. Instead of copying them out and back, the GPU state is treated as
a cache of the agent's token history (`llm::rec`, which every snapshot already stores and restores with its rows):

- `gpu::ctx_forward(hist, tokens, logits)`: the GPU state holds `GREC[..GPOS]` (a copy of the ids it has seen).
  When `hist` (the history before the new tokens) still starts with them, only the missing tail is prefilled
  (normally nothing); otherwise the engine is reset and the whole history is prefilled again from position 0.
  Then the new tokens run: one token with logits is upstream's `decode_step`, a block is `prefill` (+ `greedy_head`
  for logits); the logits are copied into the CPU engine's logits buffer, so the sampler, the tool-call grammar and
  the T54 mask stay the CPU code.
- `llm::fwd` and `llm::fwd_block` (the agent context's only forward paths) call it first. `feed` uses 512-token
  steps on the GPU (one engine call each).
- Upstream's `llm_ops` exposes reset, prefill at the current position, greedy head, decode step and
  `commit_last`; it has no state export, and the DeltaNet state cannot be rewound. So there is no speculative
  decoding on the GPU (a rejected draft needs the DeltaNet copy back) and the multi-stream background row
  (M4.8a) does not ride along; the GPU decodes one token per engine call.

Measured cost of a re-prefill: the 1915-token boot prefix in 271 to 289 ms (about 7000 tok/s, upstream's
512-token prefill chunks). A new conversation or a restore to an earlier point pays this once; a conversation that
goes on turn after turn pays nothing. GPU-side save/restore was not built: it would save at most these 0.3 s.

### The CPU state while the GPU runs

The CPU engine's KV and DeltaNet state are not advanced on the GPU. What reads them:

- Snapshots (`snap.rs`): a point saved with the GPU on keeps its rows' chunks (the token ids) and no R, like a
  thinned point. A restore on the GPU copies the rows (so the ids come back) and does not replay; a restore on the
  CPU replays from the nearest stored R, as for a thinned point, and now writes the replayed rows back to the pool.
- Engine failure: `snap::cpu_resync(pos)` restores the live point on the CPU (replaying the GPU-saved turns) and
  then prefills the turn's tokens so far, keeping the sampling RNG; the failed step then runs on the CPU.
- Switch set to N: the live state is invalidated, the next turn restores it (with the replay).
- Hibernation: the image is written with the GPU off for its duration (the point is replayed on the CPU first).
- Document cache (`/read`) and the background stream fork are off while the GPU runs (both copy CPU state).

## Boot check of agent turns (`gpu.agentcheck`)

Kernel command line `gpu.agentcheck` (with `gpu.poweroff` in a test window) runs, after the boot prefix,
three conversations from a fresh start, each three times: CPU engine, GPU engine, GPU engine with an engine failure
injected at the 8th engine step of its last turn. The memory slot is off for the check (same prompts each run).
Metric: the context token ids after the boot prefix (the user turns, tool calls, tool results and answers), CPU vs
GPU: identical, or how many are equal before the first difference. The failure run must be taken over by the CPU,
and its final CPU state (KV rows + DeltaNet, FNV) must equal a CPU replay of its ids from the boot prefix.

Both runs below are on the build with upstream's GSP heap alignment fix (llm.asm 90735c7): `GSP_INIT_DONE res=0`,
M2 smoke PASS, engine ready in 652 ms, as before.

### Systemist 2B (T137 full epoch step 18,600; GGUF Q8_0 by llama.cpp, asmbin with `--q8-round llamacpp`)

Both files come from the same merged weights. The int8 values are identical on every shared Q8_0 tensor (896
zero-scale blocks differ, both decode to 0), but the GGUF stores the DeltaNet `ssm_alpha` and `ssm_beta` in Q8_0
where the asmbin keeps them in f32, so the two engines do not run bit-identical weights here.

| Conversation | Context ids CPU / GPU | Agreement | Turn ms CPU | Turn ms GPU | Fallback run |
|---|---:|---|---|---|---|
| What is 17 times 23? Answer with the number only. | 35 / 35 | identical | 798 | 444 | taken over, state = replay |
| Which kernel version does this machine run? + Say that again in one short sentence. | 193 / 193 | differ at token 140 (second turn's answer), CPU top-2 gap 0.021, the GPU's token is the CPU's #2 | 4208, 1763 | 1038, 252 | taken over, state = replay |
| How many CPUs does this machine have? | 895 / 892 | differ at token 877 (after an 827-token tool result), CPU top-2 gap 0.024, the GPU's token is the CPU's #2 | 12428 | 3235 | taken over, state = replay |

`GPU AGENT CHECK PASS (1 of 3 conversations identical CPU vs GPU, 1052 of 1123 context tokens identical before the
first difference; fallback ok)`. On the previous run the third conversation was identical (895 / 895): the GPU's
pick at that near tie is not stable from boot to boot. The single-turn boot check of A1 on this pair prints
`GPU CHECK FAIL`: prefill cosine 0.99967 to 0.99991 (all above 0.999), but one prompt's greedy tokens split at
token 3 where the CPU top-2 gap is 0.106, above the 0.05 near-tie line (worst decode-step cosine 0.99455).

### Base Qwen3.5-2B (`--q8-round llamacpp` asmbin and the same GGUF, bit-identical int8)

| Conversation | Context ids CPU / GPU | Agreement | Turn ms CPU | Turn ms GPU | Fallback run |
|---|---:|---|---|---|---|
| What is 17 times 23? Answer with the number only. | 35 / 35 | identical | 817 | 444 | taken over, state = replay |
| Which kernel version does this machine run? + Say that again in one short sentence. | 203 / 205 | differ at token 32 (preface wording), CPU top-2 gap 0.050, the GPU's token is the CPU's #2; same tool call, same final answer | 4687, 871 | 1140, 278 | taken over, state = replay |
| How many CPUs does this machine have? | 875 / 875 | identical | 11362 | 3144 | taken over, state = replay |

`GPU AGENT CHECK PASS (2 of 3 conversations identical CPU vs GPU, 942 of 1115 context tokens identical before the
first difference; fallback ok)`.

### Reading the numbers

- Fallback: in all six conversations the injected failure was taken over by the CPU in the middle of the turn and
  the final CPU state equals a CPU replay of the same ids from the boot prefix (FNV of the KV rows and DeltaNet
  state, bit for bit). The replay covers both cases: failure in a first turn (from the boot prefix) and in a
  second turn (the first turn, saved on the GPU, is replayed by the snapshot restore).
- Speed: the GPU turn times include the boot-prefix re-prefill of every new conversation (about 0.28 s). Inside
  agent turns the GPU decodes at 108 to 153 tok/s (CPU 6 to 35 tok/s with speculation) and prefills an 827-token
  tool result in 142 ms (5819 tok/s; CPU 6804 ms, 122 tok/s). The longest conversation takes 3.2 s instead of 12 s.
- Parity: every difference left is at a CPU near tie (top-2 gap 0.050 or below) and the GPU picks the CPU's second
  token.

## F18: the long-context gap was a ringzero bug, not the engine

The first A2 runs showed one difference that was not a near tie: base 2B, "17 times 23", the GPU picked the CPU's
4th token across a 1.65 logit gap. Cause: `gpu::ctx_forward` trusted its own copy of the GPU position (`GPOS`), but
`/gen`, the bench and the boot check run the engine without going through it. The first GPU conversation after the
boot check started from `GPOS` = 0 with the engine at position 88 (the bench's sequence), so the boot prefix was
prefilled at positions 88 to 2003, on top of the bench's DeltaNet state. Later conversations were not affected
(their reset path was taken). Fix: the reset condition also compares the engine's own `position` (exported
symbol). With it, that conversation is identical on both models.

Measurement (`gpu.longcheck`, `gpu::long_check`): CPU and GPU logits on identical ids (boot prefix, the
"17 times 23" turn, then a long user text), both engines run incrementally to each checkpoint:

| Position | Base 2B cos | Base max abs diff | Systemist cos | Systemist max abs diff | Top-1 (both models) |
|---:|---:|---:|---:|---:|---|
| 1 | 0.99979 | 0.22 | 0.99979 | 0.23 | same |
| 16 | 0.99715 | 0.99 | 0.99666 | 1.19 | same |
| 64 | 0.99867 | 0.67 | 0.99933 | 0.39 | same |
| 256 | 0.99712 | 0.87 | 0.99934 | 0.49 | same |
| 512 | 0.99893 | 0.52 | 0.99919 | 0.48 | same |
| 513 | 0.99759 | 1.26 | 0.99902 | 0.85 | same |
| 1024 | 0.99825 | 0.76 | 0.99845 | 0.49 | same |
| 1536 | 0.99506 | 2.37 | 0.99632 | 1.62 | same |
| 1915 | 0.98967 | 1.70 | 0.99850 | 0.77 | same |
| 1945 (answer) | 0.99780 | 0.89 | 0.99842 | 0.58 | same (base: 16 by 1.48 on the GPU, 1.65 on the CPU) |
| 2500 | 0.99944 | 0.57 | 0.99983 | 0.26 | same |
| 3000 | 0.99983 | 0.45 | 0.99993 | 0.39 | same |
| 4096 | 0.99956 | 0.57 | 0.99976 | 0.36 | same |

Top-5 overlap is 4 or 5 of 5 everywhere. The difference does not grow with position: it moves with the content
(lowest at the end of the system prompt) and is back to 0.9996 to 0.9999 at 2500 to 4096. At 1945 the GPU gives the
same top-1 whichever way it gets there: one prefill call (flash attention for the 512-aligned chunks), the agent's
path (two single-id forwards, then the turn), one id at a time, or a decode step at 1944 (stripes attention above
1024); cos 0.998 to 0.9993 on all of them, the agent path twice with the same bytes. The engine's long-context code
(FP16 KV like the CPU, FP32 RoPE angles from the host, FP32 DeltaNet state token by token, the stripes and flash
attention paths) shows no position-dependent fault; the residual gap is FP16 arithmetic. Upstream ships no test
above 1000 positions in the vendored tree. Verdict: precision only, nothing to report upstream.

## F20: the GPU engine is deterministic; the boot-to-boot change came from the input

The systemist "How many CPUs" conversation was identical CPU vs GPU on one run and split at token 877 on the next.
Measurement (`gpu.detcheck`, `gpu::det_check`): the GPU engine on 4100 fixed ids (the long check's sequence), three
runs from a reset, FNV-1a of the whole logits buffer after each of 73 engine steps (the boot prefix in one prefill,
two single-id prefills, the user turn, 64 decode steps, a prefill to 4096, 4 decode steps above it). Run 3 starts
after a 3000-id run on other ids, so VRAM left by earlier sequences differs.

| Boot | Systemist GGUF | Runs 1, 2, 3 | All-steps hash |
|---|---|---|---|
| 1 | Q8_0 alpha/beta | bit-identical | 0x3658a24e5c4bb2cc |
| 2 | Q8_0 alpha/beta | bit-identical | 0x3658a24e5c4bb2cc |
| 3 | Q8_0 alpha/beta | bit-identical | 0x3658a24e5c4bb2cc |
| 4 | F32 alpha/beta (F19) | bit-identical | 0x7d9d48513b3e9398 |

The logits are bit-identical within a boot and from boot to boot. This matches the code: the vendored kernels have
no atomic instructions at all (no ATOM/RED macro in the SASS assembler), the MoE bucketing and scatter are
written atomic-free, and every reduction (warp shuffles, shared memory, split chunks) runs in a fixed order.

The conversation's input is what changes: its tool result is `cpuinfo()`, whose `cpu MHz` line is the TSC
calibrated at boot (3295.262, 3295.495, 3295.833, 3295.386 MHz on the four boots). With different ids the CPU
engine changes too: in the three boots above its own ids hash differs every time and its top-2 gap at token 877 is
0.112, 0.042, 0.100. Conversations with fixed tool output (`/proc/version`) give the same CPU and GPU ids hashes on
all four boots. The agent check prints both hashes now (`ids fnv cpu .. gpu ..`).

Impact: none of the state code relies on GPU bit-exactness anyway. Snapshots keep the token ids; a restore on the
GPU re-prefills them, the CPU fallback and `snap::cpu_resync` replay them on the CPU (bit-exact, checked by the
fallback run's state hash). What the GPU decides is fixed once it is in the ids. One thing a re-prefill does change:
logits after a restore are computed through other prefill chunks than the original incremental steps, so a turn
regenerated after `/undo` on the GPU can pick differently at a near tie than the first time. That is a different
path, not nondeterminism: the same path gives the same bytes.

## F19: systemist GGUF with F32 alpha/beta

The GGUF was converted again from the same merged weights with llama.cpp b11884's `convert_hf_to_gguf.py` and a
one-line local change that keeps `ssm_alpha.weight` and `ssm_beta.weight` in F32 (bf16 to f32, as the asmbin
exporter's `put_f32` does), `--outtype q8_0 --no-mtp`. Against the Q8_0 file: the same 320 tensors, the 36
alpha/beta tensors F32 instead of Q8_0, every other tensor byte-identical, metadata identical. The upstream engine
takes it without changes: the fused Q8 QKV/Z/alpha/beta projection is skipped for these layers and the separate
GEMV path handles F32 (engine ready in 651 ms; decode 169.8 tok/s with the engine's greedy head instead of 175.8,
153.5 instead of 158.0 through llm.rs: four GEMV launches instead of one fused one per DeltaNet layer).

A1 boot check on this pair: still `GPU CHECK FAIL` (worst prefill cos 0.999677, was 0.999669; worst decode-step cos
0.994412, was 0.994554). "Explain how a CPU cache works" still splits at token 3 where the CPU top-2 gap is 0.106.
So the alpha/beta precision was not the cause; the split is the engines' arithmetic at a gap just above the 0.05
near-tie line. The agent check passes (2 of 3 conversations identical, the third being the cpuinfo one above).

## Default build

`make iso` without GPU=1 compiles none of it (`llm::gpu_on()` is false, every other hook is behind
`#[cfg(feature = "gpu")]`): the systemist 2B ISO boots with SELFTEST PASS and answers an agent turn.

## What is left

- Speculative decoding and the background stream on the GPU (both need DeltaNet state copies in VRAM).
- `.asmbin` to VRAM loader (the GPU still reads its own GGUF module). For `ssm_alpha`/`ssm_beta` alone it is not
  needed: an F32 GGUF does it (F19 above).
