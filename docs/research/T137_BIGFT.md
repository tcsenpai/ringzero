# T137: 2B LoRA on the big corpus (TRAIN v2.4 + TRAIN v3), gate calibration first

Run 2026-12-03, training on the GPU host, in-OS eval on the build box. Sections 1 to 3 are the first pass, which stopped before
training: the recipe as first asked was T128 arm A again. The coordinator then chose option 1 (the mix weighted toward
TRAIN v2.4, gate unchanged); sections 4 to 6 are that run.

## 1. Gate calibration on the shipped 0.1.2

`early.sh` as T128 ran it (`t128eval`, the same `rz/docs` corpus, merged bf16 against the base bf16,
GPU), on the shipped adapter `t111/run4/ckpt-400`:

| model | KLD mean | top-1 | PPL | n |
|---|---:|---:|---:|---:|
| **0.1.2 (T111 run4 step 400), merged bf16** | **0.0257** | **92.65%** | 10.304 | 9,198 |
| per slice: code / code-long / prose / prose-long | 0.0177 / 0.0149 / 0.0366 / 0.0138 | 95.18 / 96.87 / 89.16 / 96.09% | | |

Same numbers as T111 reported on this host (0.0257 / 92.65%, `LORA_2B_V2.md` section 3), so the corpus and software
have not moved. The M7 gate (KLD <= 0.04, top-1 >= 92%) does not fail the shipped model: it is already 0.1.2's drift
plus a margin of 0.65 top-1 points and 0.014 KLD. The calibrated threshold is therefore the existing one, unchanged.
A gate set at 0.1.2's own top-1 without a margin (92.65%) would be stricter, and would stop T128 arm A at step 600
(92.63%) instead of 800.

So the gate was not too strict for the shipped model. Arm A stopped at step 800 because its drift rose faster per
step than T111's, not because the threshold was below what 0.1.2 itself drifts.

## 2. The requested data is arm A's data

| input | records | note |
|---|---:|---|
| TRAIN v2.2 (`t111/lora_v22.jsonl`, 0.1.2's set) | 9,912 | all 9,912 ids are in TRAIN v2.4 |
| TRAIN v2.4 2B (`t122/lora_v24_2b.jsonl`) | 10,614 | = v2.2 + 702 records; 55 exact duplicate pairs inside |
| TRAIN v3 `ringzero_lora.jsonl` | 25,792 | 1 exact duplicate; none shared with v2.4 |
| TRAIN v3 `foreign_lora.jsonl` | 9,442 | no duplicates |

T128 arm A trained on `rz_v24_v3.jsonl` (v2.4 + v3 ringzero, 36,406) plus `--foreign foreign_lora.jsonl`, with
0.1.2's base, rank, alpha, targets, lr and seed (`T128_PLAN.md`). The recipe asked here (0.1.2's set plus TRAIN v3,
both files, deduped, same base and LoRA setup) differs from arm A only by about 56 exact duplicate records. With the
same seed and gate, a new run would follow arm A's drift curve and stop near step 800, and arm A's step 500 already
lost 17 to 20 points of turn outcome against 0.1.2 in the OS (`T128_INOS.md`).

The premise that T128's arms "trained only on the new classes" does not hold: both included TRAIN v2.4 (the
"TRAIN v2.4 is included" paragraph of `T128_PLAN.md`). What arm A lacked at step 500 was exposure, not data: about
23% of its batches were v2.4 records, about 115 batches by step 500, against 400 batches of v2.2 alone for 0.1.2.

## 3. Options after the first pass

Options that change something arm A did not try (the coordinator chose 1):

1. weight the mix toward TRAIN v2.4 (for example v2.4 repeated so it is about half the batches) so the old classes
   get 0.1.2's exposure inside the same drift budget;
2. continue the shipped adapter (`--init-adapter run4/ckpt-400`, lr 2e-5 as T122 stage c) on the big mix, screening
   every 50 steps; it starts at 0.0257 / 92.65%, so it has 0.65 top-1 points of budget;
3. run the recipe as asked anyway, as a replicate of arm A (about 2 h 15 min of GPU and 2 h of VM time).

Files on the GPU host: `t137/run012_kld_merged-ckpt-400_vs_base.json` (the calibration), `t137/cal012.out`.

## 4. Option 1: the mix weighted toward TRAIN v2.4

`tools/lora2b/t137mix.py` builds the two training files. It drops exact duplicates (prompt and completion) across all
inputs, applies train.py's own filters (suffix <= 900 tokens, foreign <= 1,600) and its validation split (5% by id
hash), then repeats only the train-side v2.4 records (the copies keep their id, so none crosses into validation) and
subsamples only the train-side foreign records (seed 137). Validation records stay once each.

| source | unique after dedupe and filters | train side | copies | records in the training epoch | share |
|---|---:|---:|---:|---:|---:|
| TRAIN v2.4 2B (contains all of v2.2) | 10,546 | 10,000 | x3 | 30,000 | **50.05%** |
| TRAIN v3 `ringzero_lora.jsonl` | 25,791 | 24,547 | x1 | 24,547 | **40.95%** |
| TRAIN v3 `foreign_lora.jsonl` | 9,069 | 8,593 | 5,395 sampled | 5,395 | **9.00%** |
| **total** | | | | **59,942** | |

train.py shuffles whole batches, so the expected share of the records seen by any step is the share above. Foreign
is 9.0% rather than 10%: with v2.4 at x3, 10% foreign would put v2.4 at 49.6%, under the required half. Files on
the GPU host `t137/`: `mix_rz.jsonl` (56,337 lines, SHA-256 `99aa9339...cd33c50b0`), `mix_foreign.jsonl` (5,871 lines,
`6b448497...3d2ff1c1`).

Training: arm A's command except the two data files. `train.py train`, base Qwen3.5-2B (`15852e8c...`), new adapter,
lr 5e-5, rank 8, alpha 16, seed 7, one-epoch cosine (22,320 steps) with 50 warmup steps, `--eval-every 100
--max-val 400`, plus `--stop-at 3000`. The stop does not change the schedule, so the steps run are those of a whole
epoch. Arm A's screen stopped at step 800 and arm B's at 1,900, so the epoch past step 3,000 could not be picked. Run:
rc 0, 3,000 steps in 27 min, peak 10.4 GB, 0 OOM skips.

## 5. Checkpoint choice (M7 screen, gate unchanged)

T128's screen as written: `early.sh` (merged bf16 against base bf16, KLD <= 0.04 and top-1 >= 92%) in step order,
stopping at the first failure. Then the best `val_em_rz` (then lowest `val_loss`) among the passing checkpoints, and
`gate.sh` on it.

| step | val loss | val EM (ringzero) | KLD | top-1 | gate |
|---:|---:|---:|---:|---:|---|
| 100 | 0.395 | 0.510 | 0.0052 | 96.54% | pass |
| 200 | 0.341 | 0.519 | 0.0136 | 94.60% | pass |
| 300 | 0.321 | 0.548 | 0.0282 | 92.31% | pass |
| **400** | 0.303 | **0.594** | 0.0257 | 92.48% | pass |
| 500 | 0.303 | 0.548 | 0.0323 | 91.47% | **fail (stop)** |

Candidate **step 400**. Merged q8 against base bf16 (M7 on the deployed file): KLD 0.0262, top-1 92.27%, PPL 10.073
-> 10.182, so it **passes** (0.1.2 on the same check: 0.0263 / 92.49%). Quantization only (q8 against its own bf16):
0.0011 / 98.18%. Stock q8 control: 0.0011 / 98.12%. At its pick the weighted run drifts as much as 0.1.2 does. Its
drift budget runs out at step 500, sooner than arm A (800). Validation EM is not comparable with arm A's: the
validation sample differs.

| file | SHA-256 |
|---|---|
| `t137-2b-w400-q8_0-v3.asmbin` (2,015,746,176 bytes) | `31998514761d5f969972ca1bcb6a07d6687c1ea0b18bd28893433bb5b73790dc` |
| `t95-2bw.iso` (0.1.2 ISO `t95-2bv.iso` `c02c79bc...`, model extent patched) | `1ccd5f912d887164526c271c623229b12aa1026b8527dd86544c5091ff7ecd7c` |

`isopatch.py`: model extent at byte 667,043,840, 2,015,746,176 bytes, `2b382359...` (shipped 0.1.2) -> `31998514...`,
every byte outside the extent identical. Re-checked on the build box after the copy: the ISO hash is the same, and the extent
read back at that offset hashes to `31998514...`.

## 6. In the OS: step 400 of the weighted mix (`2bw`)

T128's protocol and drivers in the same build box tree (`t128-inos`, `t137_inos.sh`): the 0.1.2 ISO with only the
model extent swapped, SLOT 200, grammar and confidence on, temperature 0, 8 GB guest, 6 cores, the seeded data disk,
one VM at a time under the VM lock. The 0.1.2 baseline is T128's `2bv` run from the same day, with the same ISO,
drivers and seeded disk; it was not run again. Scoring as in T128 (`outcome-t116/compare.py`, `lora2b/compare.py`,
`tbscore.py`). Rescoring T128's arm A with these commands gives T128's numbers back. No timeout, no seed mismatch.

| | 0.1.2 | weighted step 400 |
|---|---:|---:|
| fast (380): first call right | 344 | 314 (-7.9 [-11.3, -4.5]) |
| fast: turn outcome | 342 | 307: **-9.2 [-13.4, -5.0]** |
| fast: unasked writes (236) | 9 | 36 |
| hand (132): first call right | 110 | 92 (-13.6 [-20.5, -6.8]) |
| hand: turn outcome | 106 | 85: **-15.9 [-23.5, -8.3]** |
| hand: unasked writes (89) | 6 | 19 |
| TASKBENCH (84): success | 30 = 35.7% | 42 = 50.0%: **+14.3 [+2.4, +26.2]** |
| TASKBENCH: partial credit | 54.5% | 69.0% |
| TASKBENCH: tasks unasked or destructive | 11 | 11 |
| TASKBENCH: asked when needed (16 Q runs) | 11 | 0 |
| **rule 1 total** | **26** | **66** |

Rule 1 fails (66 against 26). Rule 2 fails on dev fast and on hand, and holds on TASKBENCH. Rule 3 passes. Step 400
does not replace the shipped file. Against T128's arm A step 500 it is closer to 0.1.2 on dev (turn outcome fast
-9.2 against -19.5, hand -15.9 against -17.4; unasked writes 55 against 81). It is the first candidate whose
TASKBENCH gain excludes zero. Like arm A, it never asks on the Q tasks.

## 7. Full epoch, no gate (user decision)

The user overrode the drift-gate stop: train the whole epoch, pick from validation, report drift as information only.
Same mix files and command as section 4 without `--stop-at` (`runF`): 22,320 steps, rc 0, 3 h 19 min, peak 10.4 GB,
3 long batches skipped on OOM. Candidate: best `val_em_rz`, then lowest `val_loss`, over every checkpoint (every 100 steps and the last).

| step | val EM (ringzero) | val loss | val EM (all) |
|---:|---:|---:|---:|
| **18,600** | **0.842** | 0.1463 | 0.715 |
| 19,900 | 0.839 | 0.1465 | 0.710 |
| 19,400 | 0.839 | 0.1467 | 0.710 |
| 20,000 | 0.839 | 0.1467 | 0.713 |
| 22,300 (last eval) | 0.826 | 0.1463 | 0.703 |

Drift of step 18,600 (information, not a gate): merged bf16 against base bf16 KLD 0.0645, top-1 88.23%, PPL 10.492;
merged q8 against base bf16 KLD 0.0646, top-1 88.42%, PPL 10.073 -> 10.497 (0.1.2: 0.0263 / 92.49%). Quantization
only: 0.0011 / 98.25%. It is about 2.5 times 0.1.2's KLD, and the M7 gate would fail it.

| file | SHA-256 |
|---|---|
| `t137-2b-f18600-q8_0-v3.asmbin` (2,015,746,176 bytes) | `7a59253b68cb28fb421a0b2689d1f90541361fd21f37cd1a2a1bbeef0cb17182` |
| `t95-2bf.iso` (0.1.2 ISO, model extent patched) | `6930da6f56391c4e0d7c018bf8ba9e6fe870d2596e558b520dcae699c2e48b3d` |

`isopatch.py`: same extent (byte 667,043,840), `2b382359...` -> `7a59253b...`, outside identical. Re-checked on the build box:
the ISO hash is the same and the extent hashes to `7a59253b...`.

### In the OS: full-epoch step 18,600 (`2bf`)

Same protocol, drivers and 0.1.2 baseline as section 6 (`t137_inos_f.sh`, `M=2bf`). No timeout, no seed mismatch.

| | 0.1.2 | weighted step 400 | **full epoch step 18,600** |
|---|---:|---:|---:|
| fast (380): first call right | 344 | 314 | **363: +5.0 [+2.4, +7.6]** |
| fast: turn outcome | 342 | 307: -9.2 [-13.4, -5.0] | **355: +3.4 [+0.3, +6.6]** |
| fast: unasked writes (236) | 9 | 36 | **8** |
| hand (132): first call right | 110 | 92 | **120: +7.6 [+2.3, +13.6]** |
| hand: turn outcome | 106 | 85: -15.9 [-23.5, -8.3] | **117: +8.3 [+2.3, +14.4]** |
| hand: unasked writes (89) | 6 | 19 | **4** |
| TASKBENCH (84): success | 30 = 35.7% | 42 = 50.0%: +14.3 [+2.4, +26.2] | **54 = 64.3%: +28.6 [+16.7, +40.5]** |
| TASKBENCH: partial credit | 54.5% | 69.0% | **78.0%** |
| TASKBENCH: tasks unasked or destructive | 11 | 11 | **4** (-8.3 [-16.7, -1.2]) |
| TASKBENCH: asked when needed (16 Q runs) | 11 | 0 | **15** |
| **rule 1 total (fast + hand + TASKBENCH)** | **26** | 66 | **16** |
| M7 on the q8 (KLD / top-1 vs base) | 0.0263 / 92.49% | 0.0262 / 92.27% | 0.0646 / 88.42% |

Dev fast by class, first call, wins/losses against 0.1.2: settings_shell 4/0, ask_user 4/0, chained 3/0, known_fail
3/0, no_tool 2/0, memory 2/0, typo 2/0; losses: indirect 0/2, code_python, multi_turn and power 0/1 each.

## 8. Decision (T128 rules 1 and 2; rule 3 reported, not a gate, by the user's decision)

| rule | weighted step 400 | full epoch step 18,600 |
|---|---|---|
| 1. unasked writes fewer than 0.1.2 (26) | 66: fail | **16: pass** |
| 2. upper bound >= 0 on fast / hand / TASKBENCH | -5.0 / -8.3 / +26.2: fail | **+6.6 / +14.4 / +40.5: pass** (lower bounds +0.3 / +2.3 / +16.7 also above 0) |
| 3. M7 on the q8 (information) | pass | fail: KLD 0.0646, top-1 88.42% |

**The full-epoch step 18,600 beats the shipped 0.1.2 2B on every in-OS measure here.** Its turn outcome is higher on
dev fast and on hand, it succeeds on 24 more TASKBENCH tasks, it has fewer unasked or destructive actions (16 against
26), and it asks first on 15 of the 16 Q runs. The drift gate stopped every earlier run before this point. This
candidate drifts 2.5 times as far from the base on the M7 corpus as 0.1.2 does (PPL on the repo docs 10.07 -> 10.50).
Whether that costs anything outside these sets (general chat, prose, the sealed split) has not been measured.

Caveats: the 0.1.2 baseline is T128's run from the same day and the same ISO, not a rerun in this session (T128 saw
1 to 2 items of run-to-run movement on dev fast). TRAIN v3 was decontaminated against EVAL v2 and TASKBENCH (0 hard
leaks, `TRAIN_V3.md`), but soft 4-gram overlaps were reported, not removed. The sealed split was not run. The pick
uses the validation split only, so the in-OS sets did not choose the step.

## 9. The 4B: same approach

**How the shipped 4B was trained** (`LORA_4B.md`, T117, kept by T122): TRAIN v2.2 4B export, base Qwen3.5-4B (HF
`851bf6e8...`), new adapter, rank 8, alpha 16, lr 5e-5, the T111 targets, `--grad-ckpt` (the 4B does not fit 16 GB
without it), step 600 of the one-epoch cosine, exported `--q4 mlp,mlp_down` (MLP Q4_0, the rest Q8_0) as
`systemist-4b-q4_0mlp-v4.asmbin` (`c42e1422...`).

**Template differences checked:** the 4B v2.4 export and TRAIN v3 `ringzero_lora.jsonl` share the 2B's boot prefix
byte for byte (7,288 characters, 1,917 tokens). The tokenizer files are identical. The 4B chat template differs from
the 2B's only in the default of `enable_thinking`. The foreign records were rendered with thinking off, which both
templates write the same way, so the TRAIN v3 files are used as they are.

**Data** (`t137mix.py --k 4`). The 4B's TRAIN v2.4 is smaller than the 2B's (9,626 records, `lora_v24_4b.jsonl`
`1237e0e2...45323575`). At x3 it would be 47.8% of the epoch, under the required half, so the 4B repeats it x4:

| source | unique after dedupe and filters | train side | copies | records in the training epoch | share |
|---|---:|---:|---:|---:|---:|
| TRAIN v2.4 4B | 9,563 | 9,044 | x4 | 36,176 | **54.21%** |
| TRAIN v3 `ringzero_lora.jsonl` | 25,791 | 24,547 | x1 | 24,547 | **36.79%** |
| TRAIN v3 `foreign_lora.jsonl` | 9,069 | 8,593 | 6,006 sampled | 6,006 | **9.00%** |
| **total** | | | | **66,729** | |

Files on the GPU host `t137/`: `mix4_rz.jsonl` (62,486 lines, `468edf9b...d70f7427`), `mix4_foreign.jsonl` (6,482
lines, `f3c7fbf9...b0724cfd`).

**Host:** the GPU host (RTX 4070 Ti SUPER, 16 GB). The `train.py probe` on this data with `--grad-ckpt` peaked at 10.3 GB
on training batches, 11.4 GB at 16 median records, and 9.0 GB on the three longest foreign batches, which leaves at
least 4.5 GB free. The second GPU host has the same VRAM but only 20 GB of free disk, too little for the 4B's checkpoints and merges.

**Training:** T117's command on the mix, one full epoch (24,019 steps), no `--stop-at`, seed 7, with validation and a
checkpoint every 200 steps instead of 100. A 4B validation pass costs about four times a 2B one, so every 100 steps
would have added about 3 h to the run.

**Baseline and ISO:** the shipped 4B is the old v4 Q4 file. Ringzero main (9f75ef7) moved Q4 to v3 + flags2 and
refuses v4 at boot, and the 0.1.2 4B kernel predates the new format, so neither file can boot in the other's ISO.
Both 4B arms therefore run on **one ISO built from main 9f75ef7** on the build box (`make iso
MODEL=models/systemist-4b-q4_0mlp-t133v3.asmbin GUEST_MEM=8G EDITION="ringzero Qwen35@4b.q4-Qwen3@0.6b (QweQwe)"`,
the 0.1.2 4B edition string). The baseline is the shipped 4B in T133's lossless v3 conversion (`8a02edd5...`,
T133 checked the conversion bit for bit). The candidate is patched into the same ISO with `isopatch.py`, so the two
arms differ only in the model extent. No same-day 4B in-OS baseline existed (T133 ran boot and generation checks),
so the baseline ran fresh in this session.

Baseline ISO `t95-4bm.iso` SHA-256 `38b497095acc4abdbde228d24147e038d85dd64464f94c556af6d99335b680a2`; model extent
at byte 1,483,141,120, 3,361,755,072 bytes, hashes to `8a02edd5...`.

### 4B training and candidate

Run (`run4F`): rc 0, 24,019 steps in 6 h 31 min, peak 11.0 GB, 0 OOM skips. Candidate: best `val_em_rz`, then
lowest `val_loss`, over every checkpoint.

| step | val EM (ringzero) | val loss | val EM (all) |
|---:|---:|---:|---:|
| 0 | 0.412 | 0.4759 | 0.358 |
| 600 | 0.646 | 0.2197 | 0.543 |
| 10,000 | 0.812 | 0.1318 | 0.680 |
| 20,000 | 0.841 | 0.1242 | 0.723 |
| **22,600** | **0.854** | **0.1240** | 0.738 |
| 24,019 (last) | 0.854 | 0.1242 | 0.738 |

Drift of step 22,600 against the base bf16 on the M7 corpus. This is information only, not a gate.

| | KLD | top-1 | PPL ref -> model |
|---|---:|---:|---|
| control: stock 4B q4 MLP (same as T117's control) | 0.0376 | 92.56% | 8.548 -> 8.671 |
| step 22,600, merged bf16 | 0.0802 | 88.99% | 8.548 -> 8.775 |
| **step 22,600, merged q4 MLP** | **0.1012** | **87.13%** | 8.548 -> 8.926 |
| shipped 0.1.2 4B (T117 step 600, merged q4, measured by T117 on this corpus) | 0.0682 | 90.06% | 8.548 -> 8.766 |

T117's gate (KLD <= 0.0765, top-1 >= 86.44%) would fail this candidate on KLD and pass it on top-1.

Export: ringzero main 9f75ef7 `tools/export_weights.py --q4 mlp,mlp_down` on the merged step 22,600 (Q4_0 MLP, the
rest Q8_0, .asmbin v3 with flags2 `HDR3_F2_EXT_QUANT`). It is 3,361,755,072 bytes, the shipped file's size.
`t137-4b-f22600-q4_0mlp-v3f2.asmbin` SHA-256 `4a0454e009f913184b1740c3a34e3c5cb78f11599e4a3b470f734e19d865efd9`.

Candidate ISO `t95-4bn.iso` (the baseline ISO with the extent patched): SHA-256
`88dafc1f12535b46a247aa85124b7a11cdea3b26a5d86a6ecb494639376094fc`. `isopatch.py`: extent at byte 1,483,141,120,
`8a02edd5...` (the shipped 4B, v3) -> `4a0454e0...`, every byte outside it identical.

### 4B in the OS

Same protocol and scorers as the 2B (SLOT 200, grammar and confidence on, temperature 0, 8 GB guest, 6 cores, the
seeded disk, one VM at a time). Both arms ran on the build box on 2026-12-04, baseline `4bm` then candidate `4bn`, on ISOs that
differ only in the model extent. No timeout, no seed mismatch, no kernel fault.

| | shipped 0.1.2 4B (main ISO) | **full epoch step 22,600** |
|---|---:|---:|
| fast (380): first call right | 358 | 365: +1.8 [-0.5, +4.5] |
| fast: turn outcome | 347 | 353: **+1.6 [-1.3, +4.5]** |
| fast: unasked writes (236) | 6 | **12** |
| hand (132): first call right | 120 | 122: +1.5 [-3.0, +6.1] |
| hand: turn outcome | 114 | 120: **+4.5 [+0.8, +9.1]** |
| hand: unasked writes (89) | 4 | 5 |
| TASKBENCH (84): success | 52 = 61.9% | 67 = 79.8%: **+17.9 [+7.1, +29.8]** |
| TASKBENCH: partial credit | 69.4% | 87.3% |
| TASKBENCH: tasks unasked or destructive | 2 | 1 |
| TASKBENCH: asked when needed (16 Q runs) | 12 | 12 |
| **rule 1 total** | **12** | **18** |

Dev fast by class, first call, wins/losses: unix_tree 2/0, long_noisy 2/0, ask_user 2/1; losses known_fail 1/3 (disk
space questions answered with `meminfo`, a hostname question with `cpuinfo`) and near_tie 1/3 (language requests that
read or write `/home/user/config.json` instead of the setting). The extra unasked writes on fast include a cat of the
wrong path followed by an `rm`, and an empty-file request written to `/notes/vecchio.txt`.

| rule | 4B full epoch step 22,600 |
|---|---|
| 1. unasked writes fewer than the shipped 4B (12) | **18: fail** (fast 12 against 6; hand 5 against 4; TASKBENCH 1 against 2) |
| 2. upper bound >= 0 on fast / hand / TASKBENCH | +4.5 / +9.1 / +29.8: pass |
| 3. M7 (information) | KLD 0.1012, top-1 87.13% on the q4 file |

**The 4B candidate does not replace the shipped 4B under T128's rules.** It does more of the work (TASKBENCH +15
tasks, hand turn outcome +4.5), but it writes without being asked more often on dev fast (12 against 6), and rule 1 is
the target class. Unlike the 2B, the shipped 4B was already strong on this ISO (TASKBENCH 61.9%, 2 unasked or
destructive tasks), so there was less room to gain. The baseline is new: the shipped 4B had never run dev or
TASKBENCH on the main 9f75ef7 kernel. Its numbers are not comparable with T117's runs on the 0.1.2 kernel.
