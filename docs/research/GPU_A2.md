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
| What is 17 times 23? Answer with the number only. | 35 / 35 | identical | 780 | 453 | taken over, state = replay |
| Which kernel version does this machine run? + Say that again in one short sentence. | 193 / 193 | differ at token 140 (second turn's answer), CPU top-2 gap 0.021, the GPU's token is the CPU's #2 | 4138, 1740 | 1027, 250 | taken over, state = replay |
| How many CPUs does this machine have? | 895 / 895 | identical (two tool rounds, an 827-token tool result) | 11703 | 3250 | taken over, state = replay |

`GPU AGENT CHECK PASS (2 of 3 conversations identical CPU vs GPU, 1070 of 1123 context tokens identical before the
first difference; fallback ok)`. The single-turn boot check of A1 on this pair prints `GPU CHECK FAIL`: prefill
cosine 0.99967 to 0.99991 (all above 0.999), but one prompt's greedy tokens split at token 3 where the CPU top-2 gap
is 0.106, above the 0.05 near-tie line (worst decode-step cosine 0.99455).

### Base Qwen3.5-2B (`--q8-round llamacpp` asmbin and the same GGUF, bit-identical int8)

| Conversation | Context ids CPU / GPU | Agreement | Turn ms CPU | Turn ms GPU | Fallback run |
|---|---:|---|---|---|---|
| What is 17 times 23? Answer with the number only. | 35 / 35 | differ at token 30 (the answer's first token), CPU top-2 gap 1.653, the GPU's token is the CPU's #4 | 810 | 459 | taken over, state = replay |
| Which kernel version does this machine run? + Say that again in one short sentence. | 203 / 205 | differ at token 32 (preface wording), CPU top-2 gap 0.050, the GPU's token is the CPU's #2; same tool call, same final answer | 4745, 913 | 1144, 278 | taken over, state = replay |
| How many CPUs does this machine have? | 875 / 875 | identical | 11639 | 3156 | taken over, state = replay |

`GPU AGENT CHECK PASS (1 of 3 conversations identical CPU vs GPU, 937 of 1115 context tokens identical before the
first difference; fallback ok)`, the same on two runs.

### Reading the numbers

- Fallback: in all six conversations the injected failure was taken over by the CPU in the middle of the turn and
  the final CPU state equals a CPU replay of the same ids from the boot prefix (FNV of the KV rows and DeltaNet
  state, bit for bit). The replay covers both cases: failure in a first turn (from the boot prefix) and in a
  second turn (the first turn, saved on the GPU, is replayed by the snapshot restore).
- Speed: the GPU turn times include the boot-prefix re-prefill of every new conversation (about 0.28 s). Inside
  agent turns the GPU decodes at 108 to 153 tok/s (CPU 6 to 35 tok/s with speculation) and prefills an 827-token
  tool result in 142 ms (5819 tok/s; CPU 6804 ms, 122 tok/s). The longest conversation takes 3.2 s instead of 11.7 s.
- Parity: most differences sit at CPU near ties (gap 0.05 or below, GPU token = CPU #2). One does not: the base 2B
  arithmetic answer, prefilled at position 1950 after the 1915-token prefix, where the GPU picks the CPU's 4th
  token across a 1.65 logit gap. A1 measured logits only on short prompts from position 0; the logits cosine at
  long context is not measured yet (open item below).

## Default build

`make iso` without GPU=1 compiles none of it (`llm::gpu_on()` is false, every other hook is behind
`#[cfg(feature = "gpu")]`): the systemist 2B ISO boots with SELFTEST PASS and answers an agent turn.

## What is left

- Speculative decoding and the background stream on the GPU (both need DeltaNet state copies in VRAM).
- `.asmbin` to VRAM loader (the GPU still reads its own GGUF module); it would also give the GPU the asmbin's f32
  `ssm_alpha`/`ssm_beta`.
- Logits cosine CPU vs GPU after a long context (the boot prefix), to explain the base 2B difference at a 1.65 gap.
