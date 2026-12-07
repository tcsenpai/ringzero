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

The agent model of the 4B edition (the recommended one) of [ringzero](https://github.com/tcsenpai/ringzero) 0.1.2 and 0.1.3, an experimental
x86-64 operating system whose language model runs in ring 0. "Systemist" is a LoRA fine-tune of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) on ringzero's own tool calls: reading `/proc` and `/sys`,
files, settings, memory, programs, power, and asking the user when a request leaves out the target or the value.

| Path | What |
|---|---|
| `*.safetensors`, config and tokenizer files | the merged model, bf16, same layout as the base checkpoint (the vision tower is the base's, unchanged) |
| `lora/` | the LoRA adapter (PEFT), rank 8, alpha 16; base + adapter gives the merged weights exactly |

The ISO ships this model converted to the engine's q4 format (MLP Q4_0, the other projections and embeddings Q8_0):
`systemist-4b-q4_0mlp-v4.asmbin` in
[Pleistocene/ringzero](https://huggingface.co/Pleistocene/ringzero) (`models/`, SHA-256
`8a02edd5a0aaa2ba3847d17582b2a824696256a93c0b8a914fdfc3e625008b69`; the "-v4" in the name is historic). Since 0.1.3
the file uses upstream llm.asm's Q4 layout (`.asmbin` v3 with a flags2 capability bit). 0.1.2 shipped the same
weights in the older version-4 layout (`c42e1422...1a71bb47`, which `tools/export_weights.py --q4 mlp,mlp_down` of
0.1.2 gives byte for byte from this repository's merged weights); `tools/asmbin_v4_to_v3.py` converts it to the
0.1.3 file without changing any weight.

## Intended use

Inside ringzero, as the agent of the 4B edition. It was trained only with ringzero's system prompt,
tool list and tool-call grammar.

**Outside ringzero:** on BFCL (bf16, its own tools) it calls better when a call is right (parallel +6.5 pt) but refuses
much less (live irrelevance 77.8% -> 45.2%), and on When2Call it guesses arguments instead of asking (no call on
should-ask items 37% -> 6%); no ringzero tool names or paths leak. Prefer stock Qwen3.5-4B as a general tool caller
(docs/research/SYSTEMIST_TRANSFER.md in the ringzero repository).

## Training

- Recipe: the 2B systemist's, LoRA rank 8, alpha 16, lr 5e-5, a one-epoch cosine schedule stopped at step 600,
  with gradient checkpointing; this is step 600, the best validation exact match (83.3%), and its q4 file passes the
  quality gate below. 15.2 M trainable parameters (0.36%).
- Target projections: the attention, DeltaNet and MLP projections of every block.
- Loss on the assistant's turn only (the tool call or the answer), after ringzero's system prompt and the request.

## Data

The training data is not published for now. It is the 4B's TRAIN v2.2 in the ringzero repository: 8,924 records, each one
request to the agent with its target action (a tool call with its arguments, a question back to the user, or a plain
answer). Half are written from rules and templates, half are rewrites of those requests in the model's own words
(mostly by Qwen3.5-4B itself, the rest by Qwen3.5-9B), checked by a blind judge (the 9B) that the rewrite still asks
for the same thing. A read-only
check relabels or drops requests that only ask to read but were labelled with a write. 412 counter-examples cover
known mistakes (settings that do not exist, terse system questions, thanks after a read). Every target call passes
the tool validator, and no record overlaps the evaluation sets (6-gram, entity and exact checks). Languages: English
and Italian.

## Evaluation

The sealed test split of ringzero's tool-call evaluation: 722 requests in 27 classes, never used to train or tune
anything, run once inside the OS at temperature 0 with the grammar and confidence check on, the stock model and the
systemist on the same ISO. Wilson 95% intervals in brackets.

| 722 sealed items | stock Qwen3.5-4B q4 | **systemist q4** |
|---|---:|---:|
| turn outcome | 85.9% [83.1, 88.2] | **92.7% [90.5, 94.3]** |
| first call right | 86.3% [83.6, 88.6] | **94.6% [92.7, 96.0]** |
| fully right | 84.2% [81.4, 86.7] | **92.2% [90.1, 94.0]** |
| exact arguments | 98.1% (354/361) | 98.0% (386/394) |
| unasked writes (of 464 items that change nothing) | 14 | **10** |
| crashes, wrong y/N handling | 0, 0 | 0, 0 |

Paired turn outcome: +6.8 points [+4.2, +9.4], 72 items won and 23 lost. On the 122 hand-written items alone:
81.1% to 85.2% (+4.1, inside the intervals), against 86.8% to 93.8% on the 569 generated ones: part of the gain is in
the style of the generated requests. Biggest class gains: asking the user when the target or value is missing (17 to
28 of 30), settings (21 to 27 of 27 through the agent), power (11 to 15 of 15), multi-turn (17 to 22 of 23).

**Drift (the M7 gate).** On a fixed text corpus (16 x 512 and 2 x 4096 tokens), the shipped Q8_0 file against the
base bf16: KLD 0.0682, top-1 agreement 90.06%, perplexity 8.548 to 8.766 (+2.5%). Quantization alone already
drifts (stock q4 against bf16: KLD 0.0376, top-1 92.56%), so the gate allows the LoRA the 2B's margin on top of it:
KLD <= 0.0765 and top-1 >= 86.44%. The merged bf16 alone: KLD 0.0448, top-1 92.12%.

## Limits

- Chained requests ("read X and write it to Y") regress: 11 of 16 turns right against 14 for stock. The model was
  trained without chain records; multi_step (21 against 22 of 24), correction and mixed language lose one item each.
- One run per arm at temperature 0; the intervals are over items, not runs.
- Typos (19 of 25) and settings typed at the shell (20 of 29) stay the weakest classes.
- The model can pick a wrong tool with high confidence; ringzero's confidence check and y/N confirmation are part of
  the measured system.

Full report: `docs/research/SEALED_TEST_012.md` and `docs/research/LORA_4B.md` in the ringzero repository.

## License

Apache-2.0, as the base model.

## Citation

```bibtex
@software{ringzero_2026,
  title  = {ringzero: an x86-64 operating system with its language model in ring 0},
  author = {tcsenpai},
  year   = {2026},
  url    = {https://github.com/tcsenpai/ringzero},
  note   = {Qwen3.5-4B systemist, releases 0.1.2 and 0.1.3}
}
```
