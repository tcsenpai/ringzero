---
license: apache-2.0
base_model: Mapika/decider-0.8b
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
  - ringzero
  - decider
  - judge
  - lora
  - qwen3.5
---

# ringzero decider-0.8b goal judge

The end-of-turn goal judge of [ringzero](https://github.com/tcsenpai/ringzero) 0.1.2, 0.1.3 and 0.2.0, an experimental x86-64
operating system whose language model runs in ring 0. It is a LoRA fine-tune of
[Mapika/decider-0.8b](https://huggingface.co/Mapika/decider-0.8b) that reads one agent turn (the user's request, the
tool calls that ran with their results, any y/N exchange; not the final answer) and picks one of five options: done,
not run yet, wrong tool, looping, or only asked or answered. P(goal reached) = P(done) + P(only asked or answered).

| Path | What |
|---|---|
| `model.safetensors`, config, tokenizer, `decider/` | the merged model, bf16, a folder decider's `DecisionModel` loads like the base |
| `lora/` | the LoRA adapter (PEFT), rank 16, alpha 32, on every linear layer of the 24 blocks (186 matrices) |

Training kept only the merged model; the adapter in `lora/` was recovered from it (the rank-16 SVD of merged minus
base for each matrix, `tools/lora2b/extract_lora.py` in the ringzero repository) and checked against the merged
model (numbers in "Files" below).

Both ringzero ISOs ship this model converted to the engine's Q8_0 format as `boot/judge.asmbin`
(`decider-0.8b-judge-q8_0-v3.asmbin` in [Pleistocene/ringzero](https://huggingface.co/Pleistocene/ringzero),
`models/`). Exporting the merged weights with `tools/export_weights.py --max-seq-len 2048` gives that file byte for
byte (SHA-256 `f03078dd0e8d3e45422708d6f168bd911e01b858a01933e1f8e8cde5a0107211`). **It is off by default**:
`!set judge on` in ringzero turns it on.

## Intended use

Inside ringzero, as the judge after a turn with tool calls: below a per-model threshold (0.35 for the 4B agent, 0.75
for the 2B) the kernel shows a hint and gives the agent at most 2 more tool rounds. It was trained and measured only
on ringzero turn traces, in English and Italian, with the state layout and option list above. **Behaviour outside
ringzero is untested.**

## Training

LoRA rank 16, alpha 32, on all 186 linear layers of the 24 blocks (10.8 M parameters), AdamW lr 2e-4 with 30 warmup
steps and cosine decay, 3 epochs of 125 batches of about 8k tokens, cross-entropy on the option letter. Items are built
the way decider builds them (state first, options in the given order). The checkpoint is the epoch with the best
validation AUROC (epoch 3, 0.932).

## Data

Not published for now. 3,768 training rows: 1,508 real ringzero turns labelled from their evaluation verdicts
(ringzero's tool-call evaluations run in the OS on several kernel versions) and 2,260 synthetic ones built from right
turns (the action dropped, swapped for another tool, or repeated) to balance the five labels. Validation: 408 real
turns of other request families. Split by request family; the test turns below are never used. Languages: about
half English, half Italian.

## Evaluation

On held-out turns of the shipping evaluation set (195 per agent model: 29 failed 4B turns, 57 failed 2B turns),
failed turns judged "not reached" (recall) at a threshold that keeps false "no" on right turns at about 5%:

| | AUROC, 4B turns | AUROC, 2B turns | recall, 4B turns | recall, 2B turns |
|---|---:|---:|---:|---:|
| decider-0.8b, stock | 0.56 | 0.70 | 7% | 26% |
| **this judge** | **0.92** | **0.96** | **55 to 57%** at 5% false no | **79%** at 4 to 6% false no |

Recall is from per-model thresholds fitted on one run and applied to another (both directions). Inside the OS (Q8_0,
380 requests per model): the same verdict as the HF model on 40 of 40 parity states, about 0.65 s per judged turn
at 8 guest cores, 16 of 23 failed 4B turns and 53 of 57 failed 2B turns flagged. As a retry trigger it does not pay
yet: fully right goes up by 0.3 points on each model, because the agent rarely fixes a flagged turn. That is why it
ships off.

## Limits

- Calibrated on the stock Qwen3.5 agents' turns; ringzero 0.1.2 and later ship the systemist agents, whose failures are fewer
  and may look different. Not re-measured with them.
- English failed 4B turns are caught less often (4 of 11 or 12) than Italian ones (12 of 17).
- The recall intervals are wide (29 and 57 failed turns): 55% on the 4B is 38 to 72%.
- One run, one seed.

## Files

Checks of this repository's files: the shipped engine file from the merged weights byte for byte (above); the
adapter re-merged on the base against the merged model, and base + adapter (PEFT) against the merged model on a few
texts, in `extraction.txt`.

## License

Apache-2.0, as the base model.

## Citation

```bibtex
@software{ringzero_2026,
  title  = {ringzero: an x86-64 operating system with its language model in ring 0},
  author = {tcsenpai},
  year   = {2026},
  url    = {https://github.com/tcsenpai/ringzero},
  note   = {decider-0.8b goal judge, releases 0.1.2 and 0.1.3}
}
```
