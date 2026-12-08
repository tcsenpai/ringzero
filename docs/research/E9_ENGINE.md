# E9: engine changes from upstream llm.asm

Four upstream llm.asm changes, ported and measured against ringzero 0.1.3 (same weights, same seeds).

| Upstream PR | What it does | In ringzero |
|---|---|---|
| #153 | dynamic-chunk thread pool: workers take row chunks from a shared counter instead of fixed slices | `engine/smp.asm`, job kinds adapted to the batched prefill |
| #134 | each 32-value block is summed to an exact integer and added with one FMA, in every Q8_0/Q4_0 dot kernel | `engine/matmul.asm`, all kernels give the same bytes as each other |
| #137 | AVX-512 VNNI batch matmul, 16 rows x 16 tokens with `vpdpbusd` | `matmul_q8_0_batch_avx512`, picked at boot when the CPU has it |
| #154 | guard against reads past the token buffer | token rows clamped to the last token |

#134 changes logits in the last bits, so caches keyed on the engine build hash (boot snapshot, hibernation
image, doc cache, memory index) rebuild once. Runs stay deterministic: one state hash per model across repeats.

## Speed

Fedora box (AVX-512 VNNI), 12 vCPU KVM guest, median of 5 boots per cell. Prefill = 1915-token boot prefix,
decode = 64 tokens.

| Model | Prefill 0.1.3 | Prefill E9 | Decode 0.1.3 | Decode E9 |
|---|---:|---:|---:|---:|
| 2B Q8 | 223 tok/s | 470 tok/s | 33.2 tok/s | 37.6 tok/s |
| 4B Q4 | 86 tok/s | 176 tok/s | 19.3 tok/s | 21.7 tok/s |

Prefill gain comes from #137 (the kernel) and needs AVX-512 VNNI; on AVX-VNNI or AVX2 hosts only #153 and
#134 apply. Decode gain is #153.

## Quality: TASKBENCH

84 tasks, 117 runs per arm, same seeds. Paired bootstrap 95% CI on the per-task difference.

| Metric | 0.1.3 2B | E9 2B | 0.1.3 4B | E9 4B |
|---|---:|---:|---:|---:|
| task success | 63.1% | 61.9% | 84.5% | 86.9% |
| partial credit | 76.2% | 75.6% | 91.3% | 92.9% |
| tasks with unasked or destructive actions | 4 | 5 | 1 | 1 |
| mean turn time | 5.9 s | 5.3 s | 10.8 s | 9.5 s |
| timeouts / seed mismatches | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Success difference: 2B -1.2 points [-6.0, 3.6], 4B +2.4 points [0, 6]. 2-5 tasks flip per edition, as expected
when the logits change in the last bits. The one 2B task that gained a destructive action is in category C
(3/12 vs 5/12 there); one task, inside the noise.

Verdict: quality unchanged, turns 10-12% faster, prefill about 2x on AVX-512 hosts. All four changes merged.
