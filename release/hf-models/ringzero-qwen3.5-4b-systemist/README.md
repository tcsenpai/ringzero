---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
  - ringzero
  - tool-calling
  - lora
  - qwen3.5
---

# ringzero Qwen3.5-4B systemist

The agent model of the 4B edition (the recommended one) of [ringzero](https://github.com/tcsenpai/ringzero) 0.1.3 and 0.2.0,
an experimental x86-64 operating system whose language model runs in ring 0. "Systemist" is a LoRA fine-tune of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on ringzero's own tool calls: reading `/proc` and `/sys`,
files, settings, memory, programs, power, multi-step edits, and asking the user when a request leaves out the target
or the value. This is the second 4B systemist; the 0.1.2 one is in this repository's history.

| Path | What |
|---|---|
| `*.safetensors`, config and tokenizer files | the merged model, bf16, same layout as the base checkpoint (the vision tower is the base's, unchanged) |
| `lora/` | the LoRA adapter (PEFT), rank 8, alpha 16; base + adapter gives the merged weights exactly |

The ISO ships this model converted to the engine's q4 format (MLP Q4_0, the other projections and embeddings Q8_0):
`systemist-4b-q4_0mlp-v4.asmbin` in [Pleistocene/ringzero](https://huggingface.co/Pleistocene/ringzero) (`models/`,
SHA-256 `00353d93802be07b402e23cc7383cd62f82044098983fea8e90924c2af2084c1`; the "-v4" in the name is historic, the file is `.asmbin` v3 with upstream llm.asm's Q4 flags2
bit).

## Intended use

Inside ringzero, as the agent of the 4B edition. It was trained with ringzero's system prompt, tool list and
tool-call grammar, plus a share of records with other tool sets.

**Outside ringzero:** not measured for this model. The 2B trained on the same corpus declines or asks too often when
an offered tool fits (When2Call right-tool calls 78.9% against 92.5% for stock Qwen3.5-2B); expect the same here and
prefer stock Qwen3.5-4B as a general tool caller.

## Training

- Recipe: LoRA rank 8, alpha 16, lr 5e-5, seed 7, gradient checkpointing, one full epoch with a cosine schedule;
  this is step 20,600, the best validation exact match on ringzero records, then the lowest validation loss.
- Target projections: the attention, DeltaNet and MLP projections of every block.
- Loss on the assistant's turns only (the tool calls and the answers), after the system prompt and the request.

## Data

The training data is not published for now. About 42,000 distinct records seen in the epoch (68,000 with repeats),
each one request with its target turns, in English and Italian:

- TRAIN v2.4 for the 4B plus 419 fix records (about 10,000 records, repeated 4 times): 0.1.2's set, counter-examples
  for known mistakes, and records where a recalled note or a file's text suggests an action the user did not ask for
  (quote it, do not obey it), disk size and free space, and settings that only `!set` changes.
- TRAIN v3, ringzero part (about 25,800 records): multi-step chains checked step by step against a simulated disk.
- TRAIN v3, foreign part (a sample of about 6,200): tool calls and declines with other tool sets, in their own prompts.

Every target call passes the tool validator, and the records were checked against the evaluation sets (0 hard leaks).

## Evaluation

In the OS, once per arm at temperature 0, grammar and confidence check on, the 0.1.2 4B and this model on the same
ISO (the 0.1.2 runs are from an earlier comparison on that ISO, not repeated):

| | systemist 0.1.2 q4 | **this model, q4** |
|---|---:|---:|
| TASKBENCH tasks done (84 held-out multi-step tasks, judged on the final disk) | 52 | **71** |
| TASKBENCH partial credit | 69.4% | **91.3%** |
| TASKBENCH tasks with an unasked or destructive action | 2 | **1** |
| asked first when the task needs a question (16) | 12 | **13** |
| unasked writes, development sets and TASKBENCH | 12 | **8** |

Turn outcome against 0.1.2's 4B: +3.7 [+1.1, +6.3] points on 380 generated development requests, +4.5 [+0.0, +9.1] on 132
hand-written ones. The sealed split was not run for this 4B; the numbers here are from the development sets and TASKBENCH.

**Drift.** On a fixed text corpus, the shipped q4 file against the base bf16: KLD 0.1100, top-1 agreement 87.35%
(0.1.2's 4B: 0.068 and 90.1%).

## Limits

- Outside ringzero (see Intended use).
- One run per arm at temperature 0; the intervals are over items, not runs.
- The model can pick a wrong tool with high confidence; ringzero's confidence check and y/N confirmation are part of
  the measured system.

Full reports: `docs/research/T137_BIGFT.md` and `docs/research/T140_4BFIX.md` in the ringzero repository.

## License

Apache-2.0, as the base model.

## Citation

```bibtex
@software{ringzero_2026,
  title  = {ringzero: an x86-64 operating system with its language model in ring 0},
  author = {tcsenpai},
  year   = {2026},
  url    = {https://github.com/tcsenpai/ringzero},
  note   = {Qwen3.5-4B systemist, release 0.1.3}
}
```
