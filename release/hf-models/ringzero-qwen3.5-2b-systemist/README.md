---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
  - ringzero
  - tool-calling
  - lora
  - qwen3.5
---

# ringzero Qwen3.5-2B systemist

The agent model of the 2B edition of [ringzero](https://github.com/tcsenpai/ringzero) 0.1.3 and 0.2.0, an experimental
x86-64 operating system whose language model runs in ring 0. "Systemist" is a LoRA fine-tune of
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on ringzero's own tool calls: reading `/proc` and `/sys`,
files, settings, memory, programs, power, multi-step edits, and asking the user when a request leaves out the target
or the value. This is the second 2B systemist; the 0.1.2 one is in this repository's history.

| Path | What |
|---|---|
| `*.safetensors`, config and tokenizer files | the merged model, bf16, same layout as the base checkpoint (the vision tower is the base's, unchanged) |
| `lora/` | the LoRA adapter (PEFT), rank 8, alpha 16; base + adapter gives the merged weights exactly |

The ISO ships this model converted to the engine's Q8_0 format: `systemist-2b-q8_0-v3.asmbin` in
[Pleistocene/ringzero](https://huggingface.co/Pleistocene/ringzero) (`models/`). Exporting this repository's merged
weights with ringzero's `tools/export_weights.py` gives that file byte for byte (SHA-256 `7a59253b...0cb17182`).

## Intended use

Inside ringzero, as the agent of the 2B edition. It was trained with ringzero's system prompt, tool list and
tool-call grammar, plus a share of records with other tool sets.

**Outside ringzero:** do not use it as a general function caller. Measured in bf16 with each benchmark's own tools
and prompt, it rarely calls a tool that does not fit, but it often declines or asks when the offered tool does fit:

| | stock Qwen3.5-2B | systemist 0.1.2 | **this model** |
|---|---:|---:|---:|
| When2Call, should call: right tool called (426) | 92.5% | 94.4% | **78.9%** |
| When2Call, should ask: no call (357) | 19.9% | 7.3% | **54.1%** |
| When2Call, cannot answer: no call (417) | 57.1% | 31.7% | **83.9%** |
| BFCL v4 live_simple (258) | 71.3% | 74.4% | **58.9%** |
| BFCL v4 simple_python (400) | 76.5% | 80.0% | 77.8% |
| BFCL v4 parallel (200) | 55.5% | 68.5% | **78.5%** |
| BFCL v4 irrelevance (240) | 79.2% | 71.7% | **95.0%** |
| BFCL v4 live_irrelevance (884) | 69.8% | 44.1% | **91.5%** |

No ringzero tool names or paths leak into other tool sets. Some of its training records come from the same families
as When2Call and BFCL's irrelevance items (decontaminated against these test items), so the restraint gains are
in-distribution; the live_simple and right-tool losses are the more reliable signal. A 40-prompt chat check (no
tools, English and Italian) found no tool tags, no ringzero names, no wrong reply language and no loops.

## Training

- Recipe: LoRA rank 8, alpha 16, lr 5e-5, seed 7, one full epoch with a cosine schedule (22,320 steps); this is
  step 18,600, the best validation exact match on ringzero records, then the lowest validation loss.
- Target projections: the attention, DeltaNet and MLP projections of every block.
- Loss on the assistant's turns only (the tool calls and the answers), after the system prompt and the request.

## Data

The training data is not published for now. About 42,000 distinct records seen in the epoch (60,000 with repeats), each one request with its target turns
(tool calls with their arguments, a question back to the user, or a plain answer), in English and Italian:

- TRAIN v2.4 (10,546 records after deduplication, repeated 3 times in the epoch): 0.1.2's set (half rule-written, half rewritten by a
  larger model and checked by a blind judge) plus counter-examples for known mistakes.
- TRAIN v3, ringzero part (about 25,800 records): multi-step chains checked step by step against a simulated disk
  (results, writes only after a read, nothing changed outside the request), and program runs recorded in the OS.
- TRAIN v3, foreign part (a sample of about 5,400 of 9,069 records): tool calls and declines with other tool sets,
  in their own prompts.

Every target call passes the tool validator, and the records were checked against the evaluation sets (6-gram,
entity and exact checks, 0 hard leaks).

## Evaluation

The sealed test split of ringzero's tool-call evaluation: 722 requests in 27 classes, never used to train or tune
anything, run once inside the OS at temperature 0 with the grammar and confidence check on. Wilson 95% intervals in
brackets.

| 722 sealed items | stock Qwen3.5-2B q8 | systemist 0.1.2 q8 | **this model, q8** |
|---|---:|---:|---:|
| turn outcome | 73.1% [69.8, 76.2] | 88.5% [86.0, 90.6] | **94.5% [92.5, 95.9]** |
| first call right | 73.0% [69.6, 76.1] | 89.3% [86.9, 91.4] | **94.7% [92.9, 96.1]** |
| fully right | 67.9% [64.4, 71.2] | 88.4% [85.8, 90.5] | **94.0% [92.1, 95.5]** |
| exact arguments | 93.4% (299/320) | 99.0% (382/386) | 99.0% (386/390) |
| unasked writes (of 464 items that change nothing) | 26 | 20 | **13** |
| crashes, wrong y/N handling | 0, 0 | 0, 0 | 0, 0 |

Paired turn outcome against 0.1.2: +6.0 points [+3.9, +8.0], 52 items won and 9 lost; against stock +21.3 points.
Chained requests ("read X and write it to Y"): 15 of 16, against 7 for 0.1.2. On the 122 hand-written items alone:
87.7% (0.1.2) to 91.0%.

TASKBENCH, 84 held-out multi-step tasks judged on the final state of the disk, in the OS: 54 done against 30 for
0.1.2, partial credit 78.0% against 54.5%, 4 tasks with an unasked or destructive action against 11, and it asked
first on 15 of the 16 tasks that need a question (0.1.2: 11).

**Drift.** On a fixed text corpus (16 x 512 and 2 x 4096 tokens), the shipped Q8_0 file against the base bf16:
KLD 0.0646, top-1 agreement 88.42%, perplexity 10.07 to 10.50. This fails the drift gate the 0.1.2 models passed
(KLD <= 0.04, top-1 >= 92%); it was dropped for this model by choice, because the gate stopped every earlier run
before the in-OS results above. Short prose drifts most (top-1 82%); perplexity on prose is within 2% of 0.1.2's.
Quantization alone (this model's q8 against its own bf16): KLD 0.0011, top-1 98.25%.

## Limits

- Over-refusal with other tool sets (see Intended use).
- One run per arm at temperature 0; the intervals are over items, not runs.
- Part of the gain is in the style of the generated test requests: +3.3 points over 0.1.2 on the hand-written items,
  +6.9 on the model-written ones.
- The model can pick a wrong tool with high confidence; ringzero's confidence check and y/N confirmation are part of
  the measured system.

Full reports: `docs/research/T137_BIGFT.md` and `docs/research/T141_2B_RELEASE_CHECKS.md` in the ringzero repository.

## License

Apache-2.0, as the base model.

## Citation

```bibtex
@software{ringzero_2026,
  title  = {ringzero: an x86-64 operating system with its language model in ring 0},
  author = {tcsenpai},
  year   = {2026},
  url    = {https://github.com/tcsenpai/ringzero},
  note   = {Qwen3.5-2B systemist, release 0.1.3}
}
```
