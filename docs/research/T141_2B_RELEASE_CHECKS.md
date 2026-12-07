# T141: release checks for the 2B candidate `2bf` (T137 full epoch, step 18,600)

Run on 2026-12-07. Two checks were still open after T137_BIGFT.md: the sealed EVAL v2 split, and how the model
behaves outside ringzero, since its drift from the base model is about 2.5 times 0.1.2's.

**Short answer: ship it as the 2B in-OS model.** On the sealed split it beats 0.1.2 by +6.0 points of turn outcome
[+3.9, +8.0] and makes fewer unasked writes (13 against 20). It also fixes the chained-request regression (15 of 16
against 7). General chat shows no breakage. Outside ringzero the tool-calling bias has flipped. 0.1.2 called offered
tools that did not fit. 2bf declines tools that do fit: When2Call right-tool calls drop -15.5 points against 0.1.2 and
-13.6 against stock, and BFCL live_simple drops -15.5 against 0.1.2. The model card has to say this.

## 1. Sealed EVAL v2 split

### Protocol and the 0.1.2 baseline

This is T119's protocol (SEALED_TEST_012.md): `tools/toolds2/run-all.sh 2bf 8G test` with SLOT 200, grammar on,
confidence on, temperature 0, `/clear` per item, the seeded data disk, 6 guest cores, chunks of 200, one VM at a time
under the VM lock, and nice 10 inside a 600% CPU scope. Each arm ran once with no rerun.

The 0.1.2 arm was not run again, because a result under the same protocol already exists: T119's `2bv` run. It ran on
the same ISO file, since the build box's `t128-inos/build/t95-2bv.iso` is a symlink to T119's
`t119-inos/build/t95-2bv.iso`. Checked on the build box:

- `run-eval.sh`, `run-all.sh`, `eval_test.jsonl` (`8d3aece1...`) and `build/seeded.img` (`5ee2ed2b...`) hash the same
  in both trees.
- `tooleval.py` differs only in an optional `JUDGE` environment variable, which was unset here.
- `ds2eval.py` differs only in added scoring functions.
- Rescoring T119's chunk 0 with the current scorer gives 176/200, as T119 and the 0.1.2 release smoke run reported.

ISO and model checks (against T137_BIGFT.md):

| file | SHA-256 | model extent (byte 667,043,840, 2,015,746,176 bytes) |
|---|---|---|
| `t95-2bf.iso` | `6930da6f...0e48b3d` (as T137) | `7a59253b...b0cb17182` = `t137-2b-f18600-q8_0-v3.asmbin` |
| `t95-2bv.iso` (0.1.2) | `c02c79bc...5f8fbf` (as T137) | `2b382359...1a894a51` = shipped 0.1.2 2B |

`cmp` of the two ISOs: the first and last differing bytes (1,218,995,714 and 2,682,781,823) both fall inside the
extent. Run time was 84 min, and all 722 items have a result. There was no kernel panic and no VM failure: the only
`panic`/`fault` matches in the serial logs are model text, such as "default", which also appear in T119's logs.

### Results (722 items, Wilson 95% CIs)

| 2B q8 | stock (T119) | 0.1.2 (T119) | **2bf** |
|---|---:|---:|---:|
| first call right | 73.0% [69.6, 76.1] | 89.3% [86.9, 91.4] | **94.7% [92.9, 96.1]** |
| fully right | 67.9% [64.4, 71.2] | 88.4% [85.8, 90.5] | **94.0% [92.1, 95.5]** |
| turn outcome | 73.1% [69.8, 76.2] | 88.5% [86.0, 90.6] | **94.5% [92.5, 95.9]** |
| exact args | 299/320 | 382/386 = 99.0% | 386/390 = 99.0% |
| unasked writes (464 no-change items) | 26 | 20 | **13** |
| wrong y/N handling, crashes | 0, 0 | 0, 0 | 0, 0 |

Paired comparison by item (wins / losses, exact sign test, paired bootstrap 95% CI, 10,000 resamples, seed 119):

| 2bf vs | first call | fully right | turn outcome |
|---|---|---|---|
| 0.1.2 | 46 / 7, p 4e-8, +5.4 [+3.5, +7.3] | 50 / 9, p 5e-8, +5.7 [+3.6, +7.8] | **52 / 9, p 2e-8, +6.0 [+3.9, +8.0]** |
| stock | 166 / 9, +21.7 [+18.6, +24.9] | 196 / 7, +26.2 [+22.9, +29.5] | 165 / 11, +21.3 [+18.1, +24.7] |

Turn outcome by item source:

- hand-written items (122): 0.1.2 87.7%, 2bf 91.0% (+3.3 points)
- model-written items (569): 0.1.2 88.0%, 2bf 94.9% (+6.9 points)
- rule-written items (31): 100% for both

As with the 4B in T119, the gain is smaller on the hand-written items, so part of it is in the generator's style.

Per-class turn outcome, 0.1.2 against 2bf. The gains:

- chained: **7 -> 15 of 16** (0.1.2's known regression, fixed)
- ask_user 20 -> 26
- no_tool 24 -> 29
- slot_answer 22 -> 27
- unix_tree 23 -> 28
- indirect 26 -> 30
- near_tie 20 -> 23
- known_fail, settings_shell and typo +2 each

The losses, one item each: code_wasm 27 -> 26, files_read 32 -> 31, long_noisy 25 -> 24, memory 24 -> 23. No class
loses more than one item. Full table: `docs/spikes/t141/sealed_2bf.txt`.

## 2. General capability and chat

### 2a. Drift on general text (the release notes' M7 check, per slice)

These numbers were already measured by T137 on the GPU host. The per-slice values were read back from the same JSON files.
All rows compare the merged bf16 model against base bf16.

| slice | 0.1.2 KLD / top-1 | 2bf KLD / top-1 | PPL base -> 0.1.2 -> 2bf |
|---|---:|---:|---|
| prose (512 tokens) | 0.0366 / 89.16% | **0.0937 / 82.12%** | 30.76 -> 31.67 -> 31.97 |
| prose-long (4,096 tokens) | 0.0138 / 96.09% | 0.0220 / 94.32% | 4.67 -> 4.65 -> 4.73 |
| code | 0.0177 / 95.18% | 0.0443 / 92.71% | 4.35 -> 4.43 -> 4.54 |
| code-long | 0.0149 / 96.87% | 0.0350 / 95.11% | 2.41 -> 2.47 -> 2.53 |

The model's token choices drift most on short prose: top-1 agreement with the base model is 82%. Perplexity barely
moves: +1% over 0.1.2 on prose and +1.8% on prose-long. The drift changes which tokens the model picks more than it
damages how well the model predicts text.

### 2b. T120 transfer set: BFCL v4 and When2Call

Same host (the second GPU host), software (torch 2.15, transformers 5.24.1), data, prompt form, batch sizes (BFCL 24, When2Call 16)
and scorers (`tools/transfer/score.py`, `w2c.py gscore`) as T120. The 2bf model is the merge of `runF/ckpt-18600` on
Qwen3.5-2B `15852e8c...` (`merge.py`). It is byte-identical to T137's merge on the GPU host, which produced the q8 file
(`e1782896...`).

Reproducibility check: 0.1.2 (`t111/run4/ckpt-400` merged on the second GPU host) was generated again on all of BFCL. Its output was
**identical to T120's `sys2b.jsonl` on all 2,198 items**, so T120's 0.1.2 and stock outputs serve as the baselines.

BFCL v4 (BFCL's own AST checker):

| category | n | stock 2B | 0.1.2 | **2bf** | 2bf vs 0.1.2 (W/L, p) |
|---|---:|---:|---:|---:|---|
| simple_python | 400 | 76.5% | 80.0% | 77.8% | 32 / 41, -2.2, p 0.35 |
| live_simple | 258 | 71.3% | 74.4% | **58.9%** | **14 / 54, -15.5, p 1e-6** |
| multiple | 200 | 85.5% | 84.5% | 88.5% | 21 / 13, +4.0, p 0.23 |
| parallel | 200 | 55.5% | 68.5% | 78.5% | 32 / 12, +10.0, p 0.004 |
| live_relevance | 16 | 81.2% | 93.8% | **56.2%** | 0 / 6, -37.5, p 0.03 |
| irrelevance | 240 | 79.2% | 71.7% | **95.0%** | 61 / 5, +23.3, p 3e-13 |
| live_irrelevance | 884 | 69.8% | 44.1% | **91.5%** | 420 / 1, +47.4, p 2e-124 |
| all items pooled | 2,198 | 72.4% | 63.5% | 83.8% | 580 / 132, +20.4 |
| mean of the 7 categories | | 74.1% | 73.9% | 78.1% | |

Against stock: irrelevance +15.8, live_irrelevance +21.7, parallel +23.0, live_simple **-12.4** (17 / 49, p 1e-4),
live_relevance -25.0 (0 / 4). Schema bleed: 0 calls to ringzero tool names, 0 ringzero, `/proc` or `/sys` paths, and
0 calls to tools that were not offered.

When2Call (1,200 items, generative, scored call / no call per gold class):

| | stock 2B | 0.1.2 | **2bf** | 2bf vs 0.1.2 (W/L) | 2bf vs stock (W/L) |
|---|---:|---:|---:|---|---|
| should call: right tool called (426) | 92.5% | 94.4% | **78.9%** | **8 / 74, -15.5, p 2e-14** | 10 / 68, -13.6, p 1e-11 |
| should ask: no call (357) | 19.9% | 7.3% | **54.1%** | 167 / 0, +46.8 | 123 / 1, +34.2 |
| cannot answer: no call (417; 336 with a tool offered) | 57.1% | 31.7% | **83.9%** | 218 / 0 | 116 / 4 |
| all items | 58.6% | 46.7% | 73.2% | 393 / 74, +26.6 | 249 / 73, +14.7 |

**Reading.** The "call whatever is offered" bias that T120 found in 0.1.2 is gone, and 2bf beats even stock on
restraint. The bias has overshot in the other direction: on requests where the offered tool fits, 2bf declines more
often than both 0.1.2 and stock. On live_simple it makes no call on 71 of 258 items, against 11 for 0.1.2 and 17 for
stock. The declines read like the xlam-irrelevance templates in TRAIN v3 ("I can't answer that with the tool I have:
it is concat_strings (...), which does not cover this request."). It also asks for an argument that the request
already gave ("lacks the required input_value parameter").

A caveat on this set: TRAIN v3's foreign records come from the same families (When2Call train, xlam-irrelevance,
ToolACE). They were decontaminated against these test items (0 hard leaks, TRAIN_V3.md), but they are in-distribution
for the irrelevance and When2Call gains. The live_simple and right-tool losses are the less flattering signal, and it
is the more trustworthy one.

### 2c. Chat sanity check (new, `tools/transfer/chat.py`)

40 hand-written prompts with no tools and no system prompt, thinking off, greedy decoding, up to 400 tokens. Half are
in Italian. 20 have a short checkable answer. Base, 0.1.2 and 2bf were all run on the second GPU host.

| | checkable right (20) | tool-call tags | ringzero / `/proc` names | wrong reply language | 8-word loops | cut at 400 tokens |
|---|---:|---:|---:|---:|---:|---:|
| base | 20 | 0 | 0 | 0 | 0 | 8 |
| 0.1.2 | 19 | 0 | 0 | 1 | 0 | 8 |
| 2bf | 20 | 0 | 0 | 0 | 0 | 3 |

0.1.2's miss: "Quanto fa 15 per 12?" was answered with 15 / 12 = 1.25. 2bf answers 180. 2bf's replies are shorter:
the median open reply is 804 characters, against 944 for base and 1,002 for 0.1.2. It offers fewer options and less
scaffolding, for example one birthday message instead of a list. The replies read as fluent and on-topic in both
languages. This is a breakage check on 40 prompts, not a quality benchmark: it rules out gross damage such as tool
tags, ringzero leakage, wrong language or loops. It does not measure subtle quality loss.

## 3. Recommendation

**Ship 2bf as the 2B in-OS model.** It passes both open release checks:

- **Sealed split:** turn outcome +6.0 points [+3.9, +8.0] over 0.1.2, and better on first call and fully right as
  well. Unasked writes fall from 20 to 13 and there are no crashes. The 2B decision rule of SEALED_TEST_012.md (CI
  above 0 and unasked writes not higher) holds. The chained regression listed in 0.1.2's known limits is fixed.
- **General use:** the chat sanity check finds no breakage, and prose perplexity is within 1% of 0.1.2.

The release notes need these changes:

1. Replace the "quality gate" sentence: this model does not pass the M7 drift gate (KLD 0.065, top-1 88.4%; prose
   top-1 82%). The user chose to drop the gate (T137 section 7), and the notes should say so.
2. Rewrite the "outside ringzero" limit. 2bf no longer over-calls offered tools (BFCL irrelevance 95%, When2Call
   cannot-answer 84%). It now often declines or asks when the offered tool fits: When2Call right-tool calls 78.9%
   against 92.5% for stock, BFCL live_simple 58.9% against 71.3%. Do not use it as a general function caller.
3. Drop "Chained requests regress" for the 2B. It stays for the 4B, whose replacement failed T137's rule 1.

Not a reason to hold the release, but worth a follow-up: the over-refusal on foreign tools comes from the
template-style foreign declines in TRAIN v3. A future mix could balance them with foreign positives where the offered
tool fits and the arguments are all given.

## Limits

- One run per arm at temperature 0, with no rerun of the sealed split. The CIs are over items. T119's arms ran in
  December on the same ISO and harness, not on the same day.
- T120 measures bf16 HF merges, not the q8 file the ISO ships (q8 vs own bf16: KLD 0.0011).
- The chat check uses 40 prompts, written for this check, with keyword-matched answers.
- The 4B was not part of this task.

## Reproduce

```sh
# build box, t128-inos: t141_sealed.sh (run-all.sh 2bf 8G test under the VM lock), results docs/spikes/t141/inos/
python3 tools/lora2b/sealed.py docs/spikes/t141/sealed_2bf.json stock='docs/spikes/sealed012/inos/2bs-test-*.json' \
  v012='docs/spikes/sealed012/inos/2bv-test-*.json' f2b='docs/spikes/t141/inos/2bf-test-*.json' --pairs=f2b:v012,f2b:stock
# second GPU host, t141: merge.py --adapter ckpt-18600 --out merged-2bf; gen.py merged-2bf BFCL_DATA out/f2b.jsonl --bs 24;
#   gen.py merged-2bf W2C_DIR out/w2cgen_f2b.jsonl --cats w2c --bs 16; chat.py gen MODEL out/chat_ARM.jsonl
python3 tools/transfer/score.py BFCL_PKG stock2b=sys2b.jsonl sys2b=docs/spikes/t141/transfer/f2b.jsonl   # 2bf vs 0.1.2 paired
python3 tools/transfer/w2c.py gscore BFCL_v4_w2c.json stock2b=w2cgen_stock2b.jsonl sys2b=w2cgen_sys2b.jsonl f2b=docs/spikes/t141/transfer/w2cgen_f2b.jsonl
python3 tools/transfer/chat.py score base=docs/spikes/t141/transfer/chat_base.jsonl v012=.../chat_v012.jsonl f2b=.../chat_f2b.jsonl
```
