# MT3 (T173): CPU work on the APs while the GPU decodes

Status: assessment, then one measurement (section 6). Verdict: **no-go for overlap during decode** (CPU share per GPU
token measured at 1.3 to 1.5%); **go-later for pool jobs** (see the end). Numbers marked (est) are estimates from the
code and from GPU_A2; section 6 has the measured ones.

## 1. Facts: what happens per GPU token today

All paths are in `kernel/src/` unless noted.

- The agent context on the GPU goes through `llm::fwd` -> `gpu_fwd` -> `gpu::ctx_forward` (llm.rs:692-704, gpu.rs:402-440).
  A decode token is `op(40, id)` (upstream `decode_step`, blocking) then `fetch_logits` (DMA of vocab x 4 B from VRAM
  to a sysmem buffer, then a memcpy into the CPU engine's logits buffer, gpu.rs:352-368). Then `llm::fwd` calls
  `net::tick()` (llm.rs:710-714). The sampler (`pick_next`, argmax or top-p, plus the tool-call grammar and the T54
  mask) is CPU code on the BSP (llm.rs:108-120).
- Single-turn `/gen` has the same shape: `gpu::decode`, `net::tick`, `pick_next` (llm.rs:285-296).
- **The BSP waits on the GPU in one place**: upstream's `m2_wait_u64`, a pure spin on a fence word
  (`gpu/upstream/baremetal/drivers/nvidia_ga10x/ga10x_m2.inc:491-513`; it also polls a GR status register every 256
  spins). There is no yield, no `hlt`, no timer. The BSP is at 100% in that spin for almost the whole token.
- **The APs** sit in the asm worker loop (`engine/smp.asm:116-158`): spin for `tp_park_tsc`, then `hlt` if
  `tp_park_enable`. `park_phase(true)` is called at the start of every generation, including GPU ones (llm.rs:248,
  gpu.rs:464 and many more). With the default `Park::Idle` (smp.rs:139-146) `park_phase(true)` means park disabled:
  **on a GPU decode the APs spin at 100% on a pool that no one dispatches to.** (The CPU engine is not running; the
  matmul pool is the CPU engine's.) This is the one concrete waste today, and it is T170's area, not MT3's.
- **The pool has one dispatcher.** Jobs are a set of globals (`tp_K`, `tp_M`, `tp_n_threads`, `tp_gen`,
  `tp_done_arr`, smp.asm:287, 404, 438, 463, 478-504) written by the BSP and joined by the BSP. The BSP is the
  only thread that can start a job, and during the GPU wait it is spinning in upstream code.
- AP environment: 64 KiB stack each (`AP_STACK_SIZE`, smp.asm:25; guard page, smp.rs:96-105), no scheduler, no
  interrupts of its own besides the wake IPI and the NMI halt. The heap is `linked_list_allocator::LockedHeap`
  (mem.rs:98): a spin lock, so an AP could allocate, but a fault or a long hold on the lock would stall the BSP.
- **The CPU engine's state is stale while the GPU runs.** GPU_A2: the CPU KV and DeltaNet state are not advanced on
  the GPU; snapshots keep ids only; the background stream and the `/read` doc cache are off while the GPU runs
  (multi.rs:192 `bg_start` returns Err, docstate.rs:268, snap.rs:418, 476). Any CPU-side model work on the
  conversation needs a CPU replay first (GPU_A2: 827 tokens = 6.8 s on the CPU).
- **One global engine context.** The embedder swaps the single `g_ctx` (+ the matmul scale mode) in and out
  (embed.rs:1-7, 22-41). The sampler reads `g_ctx`'s logits buffer. So the embedder and the GPU sampler cannot
  run at the same time even on different cores; the embedder is BSP-only "between whole forward calls".

### Idle time per GPU token (est)

GPU_A2: 108 to 153 tok/s in agent turns, i.e. **6.5 to 9.3 ms per token**. The CPU part of a token is the logits
DMA and copy (about 1 MB, a few tens of microseconds each (est)), `pick_next` over the vocabulary (a few hundred
microseconds at most (est), AVX2 argmax), the grammar mask and `net::tick` (rate limited to one poll per 5 ms,
net.rs:184, 294, so mostly a timestamp compare). Total about 0.2 to 0.5 ms, **3 to 6% of a token**.

So per token: BSP idle (spinning) about 94 to 97%; each AP idle 100%. With 12 vCPUs that is about 11.9 of 12 cores
doing nothing during a GPU decode. Idle time is plentiful. The question is whether any work exists that is
independent of the next token, and the answer below is almost none.

How to measure instead of estimating: `hud_wait_tot` already counts spin iterations in `m2_wait_u64`
(`gpu/upstream/baremetal/state.inc:304`); a TSC counter around `op(40)` and around the rest of the token loop
gives the exact split.

## 2. Candidates

### A. Background stream (multi.rs bg, agentd consolidation)
Today refused while the GPU holds the conversation (multi.rs:192). The GPU engine has no second stream and no state
export (GPU_A2 "What is left"). A CPU background stream would need (1) a CPU replay of the history (seconds),
(2) the pool, whose only dispatcher is the BSP, (3) CPU decode at 6 to 35 tok/s against 108+ on the GPU. One CPU
token costs 4 to 20 GPU token times, so lockstep (M4.8a style, rows ride along in the same pass) is impossible and a
decoupled stream needs a second dispatcher. Gain: moves a consolidation (a few hundred tokens) off the idle time
between turns, but the user does not wait for it today either (it runs when idle). **Not worth it**; the real fix is
a GPU-side second stream upstream, which is outside ringzero.

### B. net::tick
Already a once-per-token call, gated to 5 ms. Moving it to an AP saves a timestamp compare. The `NET` mutex is a spin
lock with `try_lock` in `tick`, so the BSP and an AP would coexist, but the net code allocates (smoltcp buffers,
`Vec`s), so it would run with the heap lock contended. Gain about 0. A dedicated net core would help only under
heavy network traffic during decode (no such use case yet).

### C. Embedder (embed.rs)
Does not run during decode: queries are embedded before the turn (recall) and documents at write time or by the
idle indexer (fidx.rs). The recall embedding is on the critical path (first token waits for it), so overlapping it
with the same turn's decode is impossible (data dependency). The idle indexer could run during a decode, but it
shares `g_ctx` with the sampler and needs the pool dispatched from the BSP. A time-sliced variant is possible
(`embed::resume` already takes a `stop()` callback between forward calls, embed.rs:143) but it needs a split
"submit GPU step / wait GPU step" API; upstream's `decode_step` is blocking, and one 0.6B CPU forward (about
10 to 20 ms (est)) is longer than a GPU token, so it would slow the stream.

### D. Memory index (memidx.rs)
Search and add run at recall and store time, again before or after the turn. Parallelising the scoring loop over
the pool (T171) cuts recall latency, but that is a pool win and not overlap with decode.

### E. Compaction and summaries
Already run on the GPU engine (GPU_A2). The CPU residue (snapshot bookkeeping, FNV hashes, pool writes of ids) is
small with the GPU on, since snapshots keep ids only.

### F. Idea outside the brief
`decode_step` already returns the greedy id. With no grammar, mask or temperature, `fetch_logits` and `pick_next`
could be skipped per token (about 3 to 6% of a token). That is a GPU-path fast lane, not an AP overlap, and it
breaks the sampler hook points (T54 mask, grammar), so only worth doing if profiling shows the 3 to 6%.

## 3. Shared-state audit

204 `static mut` / atomic / spin sites in `kernel/src/` (the task said about 175). Top by file: llm.rs 20,
memidx.rs 19, gram.rs 17, snap.rs 14, mem.rs 14, gpu.rs 13, engine.rs 13, agent.rs 13, smp.rs 11, embed.rs 10.

| Group | Sites | Who touches them | Concurrent use by an AP candidate | Locking needed |
|---|---|---|---|---|
| llm.rs: `REC`, RNG, TEMP/TOPP bits, spec stats, logits via `g_ctx` | 20 | BSP only, per token | embedder (swaps `g_ctx`), bg stream | none works: the single `g_ctx` must become per-context; large change |
| gpu.rs: `GREC`, `GPOS`, `RB`, `ENABLED`, `FAIL_IN` | 13 | BSP only | none of the candidates | none (stay BSP-only); `ENABLED` must not flip under a running AP job |
| gram.rs: `ORDER`, `STACK`, `CUR`, `ST`, `DT` | 17 | BSP, per token (mask) | none | none |
| memidx.rs: `IX`, `ROWS`, `TXT`, `COS`, `SCORE`... (global arrays, no locks) | 19 | BSP at add/search | D (parallel scoring) | read-only parallel scan is safe if add/search stay serialised; per-thread output slices, merge on the BSP in fixed order. No lock, a generation counter (`gen`) check |
| embed.rs: `CTX_2B`, `CTX_EMB`, `TOKS`, `TEXT`, `EPOCH`, `NEXT` | 10 | BSP, one job in flight | C | one owner flag (atomic) and a rule that the sampler never runs while the embedder context is loaded; effectively a mutex on `g_ctx` |
| engine.rs / smp.rs: pool globals, `tp_*` | 24 | BSP dispatch, APs join | all pool users | one dispatcher: either a job queue lock or a second pool instance; needs asm changes |
| net.rs `NET` (spin Mutex, `try_lock` in `tick`) | 7 | BSP polls, shell | B | already locked; heap contention is the real cost |
| mem.rs heap (spin `LockedHeap`), arena atomics | 14 | everyone | any AP allocation | already locked; AP code should use no heap in the first version |
| snap.rs, agent.rs, agentd.rs | 37 | BSP | A (fork / replay) | none: serialise on the BSP |

Rule for the AP side in a first version: AP jobs are pure functions over disjoint input and output ranges, no heap,
no `static mut` writes, stack under 16 KiB of the 64 KiB. That matches T171's "no heap on APs".

## 4. Determinism

ringzero promises bit-exact runs on the CPU engine. On the GPU path the promise is already weaker: GPU_A2 shows the
GPU's near-tie picks are not stable from boot to boot. Any AP overlap must not add a second source.

- Fixed order possible (join at a fixed point, results merged by index): **D** (parallel scoring with per-thread
  slices, argmax/top-k merged in index order; the result is independent of thread count if the reduction is
  order-fixed), embedder matmul splits (already the pool's contract: the row split does not change sums).
- Fixed order only with stalls: **A** in lockstep (the GPU would wait 4 to 20x per token). A background stream
  that is advanced by wall clock (whatever the APs finished by token k) is **not deterministic**: the merge point
  depends on timing.
- Not controllable: **B** (packet arrival is timing, but it only reaches the model through tool results, which are
  already nondeterministic inputs) and anything that races on `g_ctx`.

## 5. Gain, effort, dependencies

| Candidate | Wall-clock gain on a GPU turn | Effort | Locking | Determinism risk | Needs |
|---|---|---|---|---|---|
| A background stream on APs | none on decode; consolidation moves off idle time only | very high (CPU replay, second dispatcher, async API, per-stream context) | big (`g_ctx`, pool) | high (merge point by time) | T170, T171, async pool dispatch, upstream second stream |
| B net on an AP | about 0 (3 to 6% bound for the whole CPU part, net is a fraction) | medium (AP with heap use, own loop) | `NET` already locked | low | an AP service loop |
| C embedder during decode | none for recall (dependency); idle indexer only | high (split submit/wait, `g_ctx` split) | `g_ctx` owner flag | medium | upstream async decode, T171 |
| D memidx scoring on the pool | recall latency, not decode: tens of ms to ms depending on index size (est, unmeasured) | low to medium | none beyond a serialised add/search | low if the reduction order is fixed | T171 |
| E compaction/summaries | already on the GPU | none | none | none | nothing |
| F skip logits when unconstrained | 3 to 6% of a token (est) | low, GPU path only | none | none, but changes the T54 mask hook | profiling first |

Dependencies: T170 (per-phase thread counts) is needed first to stop the APs spinning during GPU decode and to
reserve a core set; T171 (generic `fn(lo, hi)` job kind) is what D needs; for A, B, C the pool must also accept a
dispatcher that is not the BSP, or an asynchronous start-and-poll job (BSP submits, does its GPU wait, polls done
at the token boundary). T171 as specified is blocking and BSP-dispatched, so it does not enable overlap by itself.
`engine/smp.asm` and `kernel/src/smp.rs` are being edited by others, so any async dispatch change should be
sequenced after them.

## 6. Measurement (RTX 3080)

TSC counters in `gpu::ctx_forward` around each single-token step of the agent context with logits (a GPU decode
step): the engine call `op(40)` (the BSP spins in upstream's fence wait), the logits DMA to sysmem, the copy into
the CPU logits buffer, and the BSP time from the end of one step to the engine call of the next (`pick_next`, the
grammar and T54 mask, token output, `net::tick`, the history check in `ctx_forward`). The gap is counted only
between two consecutive decode steps; a prefill or catch-up in between starts a new run. They are kept: a few
`rdtsc` per token, readable at `/proc/driver/nvidia/decode_stats` (since boot; `gpu.agentcheck` resets them per
conversation and prints them). Setup: GPU A2's base 2B pair, 12 vCPUs, `gpu.agentcheck`, `gpu_threads` 1.

| Conversation (GPU run) | Steps | Engine | Logits DMA | Logits copy (CPU) | Between steps (CPU) | CPU share | Step rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 times 23 | 3 | 5694 us | 156 us | 42 us | 37 us | 1.3% | 168.6 tok/s |
| kernel version, 2 turns | 101 | 5849 us | 156 us | 36 us | 591 us (max 54007 us) | 9.4% | 150.7 tok/s |
| how many CPUs | 21 | 5841 us | 157 us | 36 us | 57 us (max 578 us) | 1.5% | 164.2 tok/s |

Second boot (the F23 fix ISO): 1.4%, 9.4%, 1.5%, the same per-bucket times within 25 us. The run with all 12 threads
on the GPU phase: 1.3%, 9.2%, 1.5%.

The 9.4% is one gap: 54 ms in the first turn of the kernel-version conversation, the same 53 to 54 ms the turn's own
stats report as token output time (`output 53 ms` on that turn, 0 to 1 ms on the others): a console redraw on one
token, not per-token work. Without it the gaps average 45 us and that conversation's CPU share is 1.4%.

So the CPU part of a GPU token is about 80 us of 6 ms: 0.5 to 0.7% for the logits copy, 0.6 to 0.9% for the loop
(sampler, grammar, output, `net::tick`), against 95 to 96% engine wait and 2.3 to 2.6% logits DMA (BSP waiting on
the copy engine, about 1 MB per token). That is under the 3 to 6% estimated above and well under the 10% line.
Candidate F (skip the logits when unconstrained) would save the DMA and the copy, about 3% of a token, and is not
worth losing the sampler hook for.

## Recommendation

**No-go on overlapping CPU work with GPU decode now.** The CPU is idle, but the work is not available: the per-token
CPU part is on the critical path (autoregressive dependency), the big CPU consumers (recall embedding, index
search, consolidation) happen before or after the turn, and the CPU model state is stale during GPU decode. The
cost of doing it (a second dispatcher or an async job API, a split `g_ctx`, stale-state replay) is high against a
gain bounded by about 3 to 6% of a token.

**Go-later** for the part that pays without overlap: T171 jobs for memidx scoring and embedder-side hashing (lower
recall latency), after T170.

Measured (section 6): CPU share per GPU token 1.3 to 1.5% (9.4% on one conversation, all of it a single 54 ms
console redraw). Under 10%: **T173 closes as no-go**. The AP waste found here is handled by T170 (`gpu_threads` 1)
and the F23 fix in the worker spin loop (MT_CORES.md).
