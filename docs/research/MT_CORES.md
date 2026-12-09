# Multithreading: per-phase cores, function jobs, topology (E13: T170, T171, T172)

## What changed

- **T170, per-phase thread counts.** `/sys/module/ringzero/parameters/prefill_threads` and `decode_threads` set
  how many threads each batched prefill pass and each one-token forward use (`0` = the `cores` setting).
  GPU=1 builds add `gpu_threads` (default `1`). The hooks are the Rust wrappers `engine::transformer_forward` and
  `engine::transformer_prefill`, and the GPU calls in `llm::run` and `llm::gpu_fwd` (no gpu.rs edit).
  A worker whose tid is at or above the count sleeps in `hlt` (engine/smp.asm `.worker_wait`). It is not counted in
  `tp_n_parked`, so jobs send it no wake IPI. When the BSP raises the count (`smp::apply`), it clears each added
  worker's resync word (dword +4 of its `tp_done_arr` line), sends one broadcast IPI and waits until each worker has
  adopted the current `tp_gen` and set the word back to 1. Without this a worker that slept through jobs could latch
  an old generation and claim a chunk of the next job while the BSP is still writing its parameters.
  Default: prefill `0` (all cores). Decode: `0` on bare metal, 3/4 of the CPUs when CPUID leaf 1 reports a
  hypervisor (6 of 8 vCPUs), from the numbers below. GPU turns: 1 thread, so the workers sleep instead of spinning
  while the BSP waits on the GPU (measured on an RTX 3080, F23 below).
- **T171, function job.** Job kind `tp_K = 3` (`tp_run`, `smp::run(n, ctx, f)`) calls `f(ctx, lo, hi, tid)` on
  chunks of `[0, n)` taken from the shared `tp_next` counter, like the other kinds. Rules for `f` (it runs on the
  APs): no heap, no locks, a few KiB of stack (64 KiB AP stacks), no engine call, and it writes only the outputs of
  its own range. A boot self-test runs a 10007-index job at every thread count from 1 to 8 and checks every index.
  The memory index's BM25 passes (term counts and lengths per entry, then the score per entry) now run on it; the
  sums and the top-2 pick stay serial on the BSP.
- **T172, topology.** Each CPU runs CPUID on itself in `ap_init` (the BSP in `smp::start`): x2APIC id and level
  shifts from leaf 0x1F, else 0xB; core type from leaf 0x1A on hybrid CPUs. Files:
  `/sys/devices/system/cpu/cpuN/topology/{physical_package_id,core_id,thread_siblings_list,core_cpus_list}`,
  `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus` on hybrid CPUs, and `physical id`, `core id`,
  `apicid` in /proc/cpuinfo.

## Method

Build box: 24-thread AVX-512 desktop, QEMU/KVM `-cpu host -smp 8`, BIOS boot, the same tools/boottest.py runs.
"Today" is an ISO built from main (the commit before this work), "mt" is the T170 ISO. Each boot runs `/prefill`
(the 1915-token boot prefix, block 32, AVX-512 VNNI) and `/bench` (64 decode tokens after the 25-token bench
prompt), with the parameters changed at the prompt between runs. 5 boots per ISO, mt and today interleaved, median
of every run of a configuration (n in the tables). "Oversubscribed": the whole QEMU process pinned to 6 host cores
(`taskset -c 0-5`) with 8 vCPUs, the shape of a VM whose vCPUs share fewer host cores (3 boots each).
Models: 2B q8 (qwen35-2b-q8_0) and 4B q4 (qwen35-4b q4_0 MLP, converted to the v3 layout).

## T170 results (tok/s)

| Model | Host | Configuration | Prefill | Decode |
|---|---|---|---:|---:|
| 2B q8 | spare cores | today | 366.82 (n=10) | 36.90 (n=20) |
| 2B q8 | spare cores | mt, prefill 8 / decode 8 | 357.97 (n=10) | 36.44 (n=15) |
| 2B q8 | spare cores | mt, decode 6 | | **38.00** (n=5) |
| 2B q8 | spare cores | mt, decode 4 | | 37.89 (n=5) |
| 2B q8 | spare cores | mt, decode 2 | | 27.47 (n=5) |
| 2B q8 | spare cores | mt, prefill 6 | 305.47 (n=5) | |
| 4B q4 | spare cores | today | 153.27 (n=10) | 21.52 (n=20) |
| 4B q4 | spare cores | mt, prefill 8 / decode 8 | 152.85 (n=10) | 22.14 (n=15) |
| 4B q4 | spare cores | mt, decode 6 | | **22.53** (n=5) |
| 4B q4 | spare cores | mt, decode 4 | | 21.00 (n=5) |
| 4B q4 | spare cores | mt, decode 2 | | 12.41 (n=5) |
| 4B q4 | spare cores | mt, prefill 6 | 124.40 (n=5) | |
| 2B q8 | oversubscribed | today | 101.59 (n=6) | 16.98 (n=12) |
| 2B q8 | oversubscribed | mt, prefill 8 / decode 8 | 99.97 (n=6) | 15.87 (n=9) |
| 2B q8 | oversubscribed | mt, decode 6 | | **37.92** (n=3) |
| 2B q8 | oversubscribed | mt, decode 4 | | 35.38 (n=3) |
| 2B q8 | oversubscribed | mt, prefill 6 | **381.58** (n=3) | |

What it shows:

- With the counts at 8 the mt ISO is today's speed (differences within the run-to-run spread).
- Decode on 6 threads with 2 workers asleep is the best decode setting in every case measured: +3.0% (2B) and
  +4.7% (4B) over today on a host with spare cores, and 2.2x when the 8 vCPUs share 6 host cores (the spinning
  workers no longer take the CPU time the working ones need).
- Prefill wants every core when the host has them (6 threads: -17% on 2B, -19% on 4B), but on 6 host cores 6
  threads run 3.8x faster than 8. Prefill keeps the default (all cores); an oversubscribed VM should write 6 to
  `prefill_threads`.
- Default chosen: decode 3/4 of the CPUs under a hypervisor (measured better in both VM shapes), all cores on bare
  metal (not measured there: on dedicated cores the decode matmuls may still gain from every core).

## Determinism

Same state hashes for every thread count and split, and the same as today's ISO:

- 2B `/prefill` (prefill 8 and 6): kv+deltanet `0x59a85b34408e94fc`, logits `0xf5b49508f720238c`, in every boot of
  both ISOs; 4B: `0x21f07f4a0d94d753` / `0x8418193e122919d4`.
- `/gen 48` (greedy, decode 8 and decode 2): the same STATE after the prompt (2B `0x7431ca2aa6f0f407`, 4B
  `0x4446ffafb808e77c`), the same 48 token ids and the same per-token logit margins.
- 2B boot SELFTEST PASS (golden ids) in every boot, also on the T171/T172 and final ISOs.
- `/search` with 115 index entries gives identical hits, cosines, BM25 values and scores with `!cores` 8, 1, 5, 8.

## T171 results

`/search` over 435 index entries (400 added notes + the 35 manual sections), 5 queries x 3, 2B ISO:

| | today | T171 |
|---|---:|---:|
| search part (cosine matmul + BM25 + sort), median | 936 us | 210 us |
| query embedding (31 tokens avg), median | 208.6 ms | 200.5 ms |
| `/index add` embedding (27 tokens), median of 400 | 167.4 ms | 170.4 ms |

The embedder itself does not change: its time is the engine's per-token forward, whose matmuls and attention already
run on the pool; it has no Rust-side per-item loop to move onto the function job. Its next step would be the
batched prefill path (the judge already uses `transformer_prefill` on its own context), not a new job kind. The BM25
values differ in the second decimal between the two ISOs because this branch edits docs/MANUAL.md, which changes
the length of one indexed manual section and so the average document length; across thread counts on one ISO they
are identical.

## T172 results

In the default guest (`-smp 8`, one thread per core) every `thread_siblings_list` is the CPU itself (`3` for cpu3).
With `-smp 8,sockets=1,cores=4,threads=2`: cpu1 `thread_siblings_list` = `0-1`, cpu5 `core_id` = `2`. Chunk
placement does not use the topology: in a VM the guest's SMT pairs are not pinned to host SMT pairs, so a
placement bench there measures nothing real, and no bare-metal box was available. The data is exposed for the
cpupm work (T160) and for a later placement change measured on real hardware.

## F23: GPU phase on GPU hardware

RTX 3080 Laptop (GA104M) passed through to a q35 + OVMF guest with 12 vCPUs, base Qwen3.5-2B (llama.cpp-rounded
`.asmbin` on the CPU, the same GGUF on the GPU), `gpu.agentcheck`, one boot per ISO in one GPU window. The same build
twice: `gpu_threads` 1 (the default) and `gpu_threads` 0 (all 12 threads, the behaviour before T170).

| | gpu_threads 0 | gpu_threads 1 | GPU A2 (before T170) |
|---|---:|---:|---:|
| GPU CHECK, engine's own greedy decode (128 steps) | 175.02 tok/s | 175.75 tok/s | 175.2 tok/s |
| GPU CHECK, bench through llm.rs (64 tokens, CPU sampler) | 156.42 tok/s | 157.78 tok/s | 157.3 tok/s |
| Agent turns, `[decode]` lines (5 turns; a 3-token answer at 75 in both) | 108.1 to 150.7 tok/s | 109.0 to 151.5 tok/s | 108 to 153 tok/s |
| Agent decode steps alone (engine + logits + loop) | 150.2, 163.5, 168.3 tok/s | 150.7, 164.2, 168.6 tok/s | |
| GPU AGENT CHECK | PASS, fallback ok | PASS, fallback ok | PASS, fallback ok |

Same context ids in both runs (2 of 3 conversations identical CPU vs GPU, 1234 of 1407 tokens identical before the
first difference, the same difference as GPU A2's base 2B run). The GPU speed does not change with the workers
asleep (within 1%); 1 thread is kept as the default because it stops 11 cores spinning for nothing.

Do the workers sleep? `tp_n_excl` (new, engine/smp.asm) counts excluded workers in `hlt`, sampled at every GPU
decode step. It read 3.00 of 11 at every step: the 3 workers above the CPU decode count (9 of 12 under a
hypervisor), which were already asleep. The other 8 were not in that `hlt`. Code reading found the gap: a worker
leaves the spin loop for the excluded-worker `hlt` only on its way out of a job, and a GPU turn runs no CPU job, so a
worker that was spinning when the BSP lowered the count (park off during a generation with the default `Park::Idle`)
would spin through the whole GPU turn. Fix: the spin loop checks `tp_n_threads` and goes to the excluded-worker wait
at once. With the fix (second window, same check, PASS, 157.60 tok/s through llm.rs, the same ids) the counter
still read 3: in this check the other 8 were parked in the idle-park `hlt` (counted in `tp_n_parked`), left there
by the CPU run before it; with the fix none of them can be spinning, since a spinning excluded worker would move to
the excluded `hlt` within one loop. The case the fix covers in normal use is a turn that ran a CPU pool job (recall
embedding, the memory index search) before its GPU decode. `/proc/driver/nvidia/decode_stats` now shows both
counters ("workers in hlt: N excluded + M parked"); that line was added after the windows and is not measured.

## T174: embedder on the batched prefill

`embed::resume` now runs the embedder's tokens through `transformer_prefill` in blocks of the prefill block size
(32), like the judge does on its context. The last token always runs alone through `transformer_forward`: that call
leaves the token's pre-norm hidden state in `BUF_X`, which the pooling reads, and a prefill pass with
`compute_logits` 0 does not write it. Slicing for the idle indexer (`stop()` between passes) is kept, now between
blocks. A boot check embeds three fixed texts (a 4-token doc, a 36-token query, a 59-token doc) both ways and
compares the 1024 floats bit for bit (`embed: prefill check ... PASS`); on any difference the embedder stays one
token per pass. The check costs about 0.8 s of boot.

Same method as above (2B q8, `-smp 8`, BIOS), main vs this branch, 2 boots each, 5 queries x 3 per boot through
`/embed -q` (32 to 34 tokens with the instruction prefix):

| | main | T174 |
|---|---:|---:|
| query embedding, median (n=32) | 196 ms | 34 ms |
| boot check, 36-token query, batched vs per token | | 47 to 49 ms vs 215 to 217 ms |
| boot check, 59-token doc, batched vs per token | | 58 to 62 ms vs 347 to 360 ms |

Exactness: max abs difference 0 on all three boot-check texts in every boot. The full `/embed -v` vectors of a query
and a document print the same text on both ISOs. `/prefill` still gives kv+deltanet `0x59a85b34408e94fc`, logits
`0xf5b49508f720238c`; SELFTEST PASS in every boot. Queries of 34 tokens take about 6 ms more than those of 33: the
block of 1 left before the last token runs as a one-token forward.

## Limits

- The decode default is VM-only; bare-metal numbers are missing.
- Excluded workers sleep only with x2APIC and parking not `off` (no xAPIC MMIO wake yet).
