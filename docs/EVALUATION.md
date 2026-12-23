# Evaluation Log

> **Read this first (2026-12-22):** 65 of the 150 PR-LPCD val images show a plate that is also in train.
> Every plate accuracy, CER and mAP below on the full val set is inflated. See "Leakage in the PR-LPCD split". The leak-free results are in "Experiment 3", "Experiment 4", "4b" and "4c"; **4c is the main comparison on PR-LPCD**, and Experiment 5 tests the same models on independent real photos.

## Baseline 1: YOLO11n character detector on PR-LPCD (2026-12-09)

**Setup**
- **Data:** PR-LPCD, real Punjab plates. 500 train / 150 val, 37 classes (A–Z, 0–9, PUNJAB).
- **Model:** `yolo11n.pt` (COCO-pretrained), image size 512, batch 16, seed 0, on Apple M1 Pro (MPS).
- **Augmentation:** horizontal and vertical flips **off** (a mirrored character is a different glyph), ±5° rotation, mosaic on except for the last 15 epochs.
- **Training:** stopped early at epoch 80 (patience 25). Best checkpoint at epoch 55. Took 26 minutes.
- **Reproduce:** `uv run python scripts/train_char_baseline.py`, then `scripts/eval_plate_accuracy.py`.
- **Run folder:** `experiments/runs/char_baseline_yolo11n/` (also logged to MLflow in `experiments/mlflow.db`).

### Character-level (box) metrics, val

| mAP50 | mAP50-95 |
|---|---|
| 0.867 | 0.712 |

### Plate-level metrics, val (150 plates)

The reading is the full plate string, rows top to bottom and left to right, with "PUNJAB" dropped.

| conf | Plate exact-match | CER | 1-row plates | 2-row plates |
|---|---|---|---|---|
| 0.25 | 72.0% | 6.0% | 6/14 | 101/135 |
| **0.40** | **73.3%** | **5.2%** | 6/14 | 103/135 |
| 0.50 | 74.0% | 5.3% | 7/14 | 103/135 |

> **Decoder update (2026-12-09).** Small glyphs (year, suffix) now join the full-size row they overlap, instead of forming their own row. Re-scored with the new decoder:
> - conf 0.25: 71.3% plate accuracy / 6.4% CER
> - **conf 0.40: 72.7% / 5.6%**
> - conf 0.50: 73.3% / 5.5%
>
> 1-row plates are still 6/14. Their low score is a model problem, not a reading-order artefact. Results in `plate_eval_v2_conf*/`. The table above is kept for the record.

**Headline:** a character mAP50 of 0.87 becomes only **~73% of plates read exactly right.** One wrong character ruins the plate. This is why plate-level accuracy, not mAP, is the metric to report.

### Failure analysis (conf 0.40, 40 wrong plates)

| Error type | Plates | Share |
|---|---|---|
| **Missed characters** (prediction shorter) | 22 | 55% |
| Extra or duplicate characters | 8 | 20% |
| Same length, wrong character | 10 | 25% |

- **Main failure: missed characters.** Small characters are dropped: the year digits (e.g. `LEA205570 → LEA5570`), the first letter of three-letter codes (`MNA… → A…`, `GAN711 → AN711`) and the third letter (`LEP460 → LE460`).
  - **Likely causes:** small glyphs at 512 px, and rare letters such as M, G and P getting too few training examples (see the class imbalance in LITERATURE_REVIEW §1.2.0).
- **Confusions** are the classic look-alikes: 6↔4, 9↔7/8, Q↔O, V↔Y, 2↔4/7.
- **1-row plates are much worse** (6/14, 43%) than 2-row plates (76%). There are only 14 of them in val, so this needs more data.
- **Worst cases** (`lp_0019`, `lp_0469`, `lp_0463`) are near-total failures. Check them visually for blur or tilt.

### Caveats (these numbers are optimistic)

1. **No separate test set.** The 150 val plates were also used for early stopping and picking the checkpoint and threshold. All results must be re-run on a held-out set before they go in a paper.
2. **Within-dataset only.** Train and val come from the same source, with the same city bias (mostly Lahore). Per Laroca et al. (2022), expect a large drop on other datasets.
3. **Single seed.** Paper numbers need ≥3 seeds with mean ± std.

### Next experiments (ordered by expected gain)

1. Larger image size (640/768) and `yolo11s`, aimed at the missed small characters.
2. Pretrain on synthetic PS-LPCD (regenerate locally), then fine-tune on PR-LPCD. This is the authors' recipe, so it's the baseline to beat.
3. Class-balanced sampling or synthetic plates with rare letters (I, J, Q, T, U).
4. Cross-dataset test: train on PR-LPCD, test on a Roboflow Pakistani set or our own non-Lahore plates.

## Experiment 2: synthetic pretraining, then fine-tune on PR-LPCD (2026-12-09)

Script: `scripts/exp_synth_pretrain.sh`. Data: 5,000 plates from our generator (`data/processed/synth_5k`, seed 1, 39 classes, 9 templates). Steps: pretrain YOLO11n for 25 epochs on synthetic data only, then fine-tune on PR-LPCD train (500) with the Baseline 1 settings (imgsz 512, seed 0, patience 25). Evaluated on the same 150-plate PR-LPCD val set with the same decoder (v2).

| Model | mAP50 | mAP50-95 | Plate acc @0.25 / 0.40 / 0.50 | CER @0.40 | 1-row / 2-row @0.40 |
|---|---|---|---|---|---|
| Synthetic only (zero-shot on real) | – | – | – / 20.7% / – | 28.5% | 1/14, 30/136 |
| Baseline 1 (COCO → PR-LPCD) | 0.867 | 0.712 | 71.3 / 72.7 / 73.3% | 5.6% | 6/14, 103/136 |
| **Synth → PR-LPCD** | **0.946** | **0.780** | 69.3 / 72.0 / **75.3%** | 6.1% | 8/14, 100/136 |

Run details: pretraining took 0.9 h (synthetic val mAP50 0.9996). Fine-tuning stopped early at epoch 59 (best epoch 34, 1.9 h).

### Reading the results
- **Domain gap is large.** A model trained only on our synthetic plates reads 20.7% of real plates exactly (CER 28.5%). It works but is far from real-ready, which supports reporting this gap as a finding.
- **Box quality improves clearly.** mAP50 rose by 7.9 points and mAP50-95 by 6.8 points over the baseline on the same val set. Synthetic pretraining helps the detector localise and classify characters.
- **Plate accuracy does not clearly improve.** It is better at conf 0.50 (+2.0 points, 3 plates) and slightly worse at 0.25 and 0.40. With 150 plates, one plate is 0.67 points and the standard error is about ±3.6 points, so **none of these plate-level differences are significant**. One-row plates improved from 6 to 8 of 14 (too few to conclude).
- The mAP gain without a plate-accuracy gain suggests the remaining errors are mostly the "hard" ones (missed or merged characters on blurred plates, see Baseline 1 failure analysis), which better box precision alone doesn't fix.

### Caveats
- Single seed for each run; val is used both for early stopping and for reporting (no held-out test set).
- The nine templates are approximations, and only the three Punjab ones are checked against real plates. PR-LPCD is almost all Punjab, so this experiment does not test the non-Punjab templates.
- The baseline was trained with 37 classes and this run with 39 (URDU and HEADER added). Neither extra class appears in PR-LPCD val, so mAP is averaged over the same classes.

### Next steps suggested by this result
1. Repeat both runs with 3 seeds to get error bars before claiming any plate-level difference.
2. Narrow the domain gap: make the synthetic blur, low-resolution and lighting augmentation stronger and closer to PR-LPCD, and mix synthetic and real data during fine-tuning instead of training on them in sequence.
3. Build a held-out test set (for example a cross-dataset set of non-Lahore plates), so model selection and reporting use different data.

## Experiment 2b: 3 seeds for Baseline 1 and synthetic pretraining (2026-12-10)

Script: `scripts/exp_seeds.sh` (seeds 1 and 2; seed 0 is the earlier runs). Settings are unchanged except the training seed. **The synthetic-pretrained checkpoint is shared across seeds**, so the spread below is fine-tuning variance only, not pretraining variance. Values are mean ± sample standard deviation over seeds 0, 1 and 2, with the per-seed values in brackets.

| Metric (PR-LPCD val, 150 plates) | Baseline 1 | Synth → PR-LPCD | Difference |
|---|---|---|---|
| mAP50 | 0.877 ± 0.013 [0.867, 0.891, 0.872] | **0.947 ± 0.001** [0.946, 0.948, 0.947] | +0.070 |
| mAP50-95 | 0.718 ± 0.007 [0.712, 0.726, 0.717] | **0.777 ± 0.005** [0.780, 0.771, 0.781] | +0.059 |
| Plate acc @0.25 | 71.1 ± 1.7% [71.3, 69.3, 72.7] | 70.4 ± 1.0% [69.3, 71.3, 70.7] | −0.7 |
| Plate acc @0.40 | 72.9 ± 1.0% [72.7, 72.0, 74.0] | 74.0 ± 2.0% [72.0, 76.0, 74.0] | +1.1 |
| Plate acc @0.50 | 73.1 ± 0.4% [73.3, 72.7, 73.3] | **74.9 ± 0.4%** [75.3, 74.7, 74.7] | +1.8 |
| CER @0.50 | 5.85% | 5.39% | −0.46 |
| 1-row plates correct @0.50 (of 14) | 7, 8, 7 | 8, 8, 9 | +1 |

Paired McNemar test per seed, comparing the two models on the same val plates. "Fixes" means plates only the synthetic model reads correctly; "breaks" means plates only the baseline reads correctly.

| conf | Seed 0 fixes / breaks (p) | Seed 1 | Seed 2 |
|---|---|---|---|
| 0.40 | 11 / 12 (1.00) | 14 / 8 (0.29) | 11 / 11 (1.00) |
| 0.50 | 9 / 6 (0.61) | 11 / 8 (0.65) | 9 / 7 (0.80) |

### Conclusions
- **The detection gain is robust.** Every synthetic-pretrained seed beats every baseline seed on mAP50 and mAP50-95, and the seed spread of the synthetic model is much smaller (mAP50 sd 0.001 vs 0.013). Synthetic pretraining makes training more stable as well as more accurate at the box level.
- **The plate-accuracy gain is small and not significant.** At conf 0.50 the synthetic model is ahead on all three seeds (+1.8 points on average), but on a per-plate paired test no seed reaches p < 0.05. The two models fix and break similar numbers of plates: they make *different* errors, not fewer. That suggests an ensemble or a better decoder may gain more than either model alone.
- Claim for the paper: "synthetic pretraining improves character-detection mAP50-95 by about 6 points (3 seeds) and reduces seed variance. Plate-level accuracy improves by 1–2 points at a matched threshold, which is not statistically significant on the 150-plate PR-LPCD val set." A larger, held-out test set is needed to resolve plate-level differences of this size.

## Leakage in the PR-LPCD split (2026-12-22)

Script: `scripts/check_leakage.py`. Found while checking duplicates for the held-out test set: the dataset's own train/val split puts different photos of the same plate on both sides. Train has 500 images of 338 distinct plate numbers. Val has 150 images of 132 distinct numbers, and **65 val images (43%) show a number that is also in train**.

Existing checkpoints, re-scored separately on the two parts of val (conf 0.50, mean of seeds 0, 1, 2):

| Model | All val (150) | Plate also in train (65) | **Unseen plates (85)** |
|---|---|---|---|
| Baseline 1 | 73.1% | 93.8% | **57.3%** (49, 48, 49 correct) |
| Synth → PR-LPCD | 74.9% | 89.7% | **63.5%** (54, 54, 54 correct) |

- **Use the unseen-plate numbers.** About 57% (baseline) and 64% (synthetic pretraining) are the fairer estimates; the 73–75% figures are not.
- On unseen plates, synthetic pretraining is ahead by 6.3 points at conf 0.50 on all three seeds. This is still **not significant**: paired McNemar p = 0.23, 0.18 and 0.27 (fixes / breaks 8/3, 10/4, 9/4). At conf 0.40 the gap is 4.3 points on average (p = 1.00, 0.14, 0.81).
- The seen/unseen gap may also partly reflect different difficulty of the two groups, not only memorisation.
- Checkpoints were still selected by early stopping on the full val set, so the unseen numbers are cleaner but not a true held-out result. The mAP figures have not been recomputed.
- For the paper: re-split PR-LPCD by plate number and retrain. Anyone using the published split has this problem, which is worth reporting.

## Experiment 3: leak-free split, new templates, 3 seeds (2026-12-22)

**Use these numbers instead of Baseline 1 and Experiments 2 and 2b.** Scripts: `scripts/exp_grouped.sh` (runs), `scripts/compare_grouped.py` (plate-level statistics).

- **Split:** PR-LPCD regrouped by plate number and near-duplicate hash. Train 420 images / 261 plates, val 80 / 61 (early stopping only), test 150 / 98 (reporting only). No plate number is shared.
- **Models:** YOLO11n, imgsz 512, up to 100 epochs, patience 25, seeds 0–2. The synthetic model is pretrained for 25 epochs on 5,000 plates from the 11 current templates; that checkpoint is shared by all seeds.
- Values are mean ± sample sd over seeds, with per-seed values in brackets.

| Metric (real test, 150 images) | Synthetic only | Baseline | Synth → real |
|---|---|---|---|
| mAP50 | – | 0.866 ± 0.009 [0.867, 0.874, 0.857] | **0.936 ± 0.004** [0.932, 0.940, 0.936] |
| mAP50-95 | – | 0.708 ± 0.009 [0.708, 0.717, 0.700] | **0.771 ± 0.008** [0.764, 0.780, 0.770] |
| Plate acc @0.40 | 26.0% | 69.1 ± 1.0% [69.3, 68.0, 70.0] | 71.8 ± 2.1% [69.3, 73.3, 72.7] |
| Plate acc @0.50 | 23.3% | 69.3 ± 1.8% [67.3, 70.0, 70.7] | 72.2 ± 1.9% [70.0, 73.3, 73.3] |
| CER @0.50 | 24.9% | 6.2 ± 0.4% | 5.6 ± 0.7% |

**Plate-level difference at 0.50: +2.9 points, 95% CI −2.0 to +8.1** (bootstrap over the 98 plate numbers, seed-averaged). At 0.40: +2.7, CI −2.3 to +7.7. McNemar per seed at 0.50, fixes / breaks: 16/12 (p = 0.57), 14/9 (0.41), 12/8 (0.50). Not significant.

### Conclusions
- The mAP gain holds without leakage: about +7 points mAP50 and +6 points mAP50-95, with every synthetic seed above every baseline seed.
- The plate-accuracy gain has the same sign on all seeds at 0.50 but is not shown to be real. The test set is too small for a 3-point effect.
- The drop from 73–75% to 69–72% is not a clean measure of leakage, because the test images and the training-set size also changed.

### Fancy plates
**Reading** (250 synthetic fancy plates, conf 0.50):

| Synthetic only | Baseline | Synth → real |
|---|---|---|
| 65.2% | 0.1% [0, 0, 0.4] | 4.3% [4.8, 3.2, 4.8] |

Fine-tuning on Punjab plates alone erases most of the fancy-plate reading learned in pretraining (catastrophic forgetting). The 65.2% is optimistic: these plates use the same fonts as pretraining. Next experiment: train on real and synthetic plates together.

**Flagging** (`fancy_cls_yolo11n`, YOLO11n-cls, trained on synthetic plates only):

| Test | Flagged as fancy |
|---|---|
| Synthetic fancy, 5 fonts never seen in training | 499 / 500 |
| Same images in greyscale | 483 / 500 |
| Synthetic standard | 0 / 500 (greyscale 4 / 500) |
| Real PR-LPCD, assumed standard | 2 / 650 false alarms (`lp_0127`, a blurred plate; `lp_0523`, strong red light) |

The greyscale result means it does not rely on colour alone. **Recall on real fancy plates is unknown.** The synthetic ones are obvious (bright colours, novelty fonts, name words); real ones can be subtler, so expect lower recall.

### Run note
The first attempt ran out of MPS memory while scoring `g_synth_s0`, with other large models loaded on the machine. The script was made resumable and scoring moved to the CPU; two models re-scored on the CPU at conf 0.50 gave identical errors. No training run was interrupted.

### Caveats
One shared pretrained checkpoint, one dataset, almost all Punjab plates, 98 distinct test plates.

## Experiment 4: fine-tuning on real and synthetic plates together (2026-12-22)

> **Read with Experiment 4b:** a control shows that much of the real-plate gain comes from more training steps, not from the synthetic plates.

Scripts: `scripts/make_mixed_set.py`, `scripts/exp_mixed.sh`, `scripts/compare_grouped.py`. Same split, pretrained checkpoint, settings, seeds and real-only early stopping as Experiment 3. The fine-tuning set is the 420 real train plates plus 420 synthetic ones (210 fancy, 21 from each of the 10 standard templates).

| Metric (mean ± sd, 3 seeds) | Synthetic only | Baseline | Synth → real | **Synth → real + synth** |
|---|---|---|---|---|
| Real test mAP50 | – | 0.866 ± 0.009 | 0.936 ± 0.004 | **0.949 ± 0.010** |
| Real test mAP50-95 | – | 0.708 ± 0.009 | 0.771 ± 0.008 | 0.778 ± 0.008 |
| Real test plate acc @0.40 | 26.0% | 69.1 ± 1.0% | 71.8 ± 2.1% | **76.9 ± 1.4%** |
| Real test plate acc @0.50 | 23.3% | 69.3 ± 1.8% | 72.2 ± 1.9% | **76.2 ± 1.7%** [78.0, 76.0, 74.7] |
| Real test CER @0.50 | 24.9% | 6.2% | 5.6% | **4.7%** |
| Synthetic fancy plates read (250) | 65.2% | 0.1% | 4.3% | **57.1 ± 0.2%** |
| Synthetic standard plates read (436, 10 templates) | 96.8% | 4.3% | 40.9% | **92.0%** |

Plate accuracy differences on real test at conf 0.50 (95% CI, bootstrap over 98 plate numbers, seed-averaged):

| Comparison | Difference | 95% CI | McNemar per seed: fixes/breaks (p) |
|---|---|---|---|
| Baseline → mixed | **+6.9** | +2.2 to +11.9 | 19/3 (<0.01), 18/9 (0.12), 17/11 (0.34) |
| Synth → real vs mixed | +4.0 | +0.8 to +6.8 | 17/5 (0.02), 8/4 (0.39), 7/5 (0.77) |

### Conclusions
- **First plate-level gain supported by the data, but its cause is not isolated (see 4b).** The interval over plates excludes zero against the baseline, at both thresholds. Single seeds are mostly not significant alone, so report the seed-averaged interval, not one seed.
- **Mixing prevents most of the forgetting**, for fancy plates and for non-Punjab templates, with no cost on real Punjab plates.
- Fine-tuning on Punjab plates alone also cuts synthetic standard-plate reading from 97% to 41%, so the forgetting is not specific to fancy plates.

### Caveats
- An epoch has twice as many images, so the mixed model gets more training steps. The gain over Synth → real may partly come from that. Experiment 4b tests this.
- The test set has now been used for three models. No setting was tuned on it, but confirm on new data before a strong claim.
- Synthetic scores are optimistic: same generator and fonts as training. Real fancy and real non-Punjab accuracy is unknown.
- One pretrained checkpoint, 98 distinct test plates, almost all Punjab.

## Experiment 4b: control for extra training steps (2026-12-22)

Run: `SET=real_x2 NAME=ctrl scripts/exp_mixed.sh`. Same as the mixed model (pretrained checkpoint, settings, seeds, steps per epoch), but the synthetic half is replaced by a second copy of the real plates.

| Metric (mean ± sd, 3 seeds) | Synth → real | Control: synth → real ×2 | Synth → real + synth |
|---|---|---|---|
| Real test mAP50 / mAP50-95 | 0.936 / 0.771 | 0.937 ± 0.017 / 0.787 ± 0.015 | 0.949 ± 0.010 / 0.778 ± 0.008 |
| Real test plate acc @0.40 | 71.8 ± 2.1% | 76.4 ± 1.0% | 76.9 ± 1.4% |
| Real test plate acc @0.50 | 72.2 ± 1.9% | 74.4 ± 1.0% [74.7, 75.3, 73.3] | 76.2 ± 1.7% |
| Real test CER @0.50 | 5.6% | 4.9% | 4.7% |
| Synthetic fancy plates read (250) | 4.3% | 2.3 ± 0.6% | **57.1 ± 0.2%** |
| Synthetic standard plates read (436) | 40.9% | 33.3% | **92.0%** |

Control → mixed on real test: **+1.8 points at 0.50 (95% CI −1.3 to +5.1)** and +0.4 at 0.40 (CI −3.0 to +3.9).

### Conclusions
- **On real Punjab plates, mixing in synthetic data has no demonstrated benefit over the same number of steps on real data.** This corrects the reading of Experiment 4: much of the gain over Synth → real comes from longer training.
- **Mixing is what prevents forgetting.** With equal steps and no synthetic plates, fancy and non-Punjab reading stays low (2% and 33%, against 57% and 92%). This is the well-supported claim for synthetic data here.
- **The baseline comparison is not matched for steps.** All three baseline seeds ran to the 100-epoch cap at half the steps per epoch, so they may be undertrained. The +6.9 points of the mixed model over the baseline therefore mixes pretraining, synthetic data and training length. **Resolved in 4c: the baseline does not improve with matched steps.**

## Experiment 4c: baseline with matched steps (2026-12-23)

**This is the main comparison to report.** Run: `SET=real_x2 NAME=base2 INIT=weights/yolo11n.pt scripts/exp_mixed.sh`. COCO weights, real plates only (each listed twice), same settings, seeds and steps per epoch as the control and mixed models.

| Metric (mean ± sd, 3 seeds) | Matched baseline (no synthetic) | + synthetic pretraining (4b control) | + pretraining and mixing (Exp. 4) |
|---|---|---|---|
| Real test mAP50 | 0.871 ± 0.023 | 0.937 ± 0.017 | **0.949 ± 0.010** |
| Real test mAP50-95 | 0.712 ± 0.020 | **0.787 ± 0.015** | 0.778 ± 0.008 |
| Real test plate acc @0.40 | 69.8 ± 1.5% | 76.4 ± 1.0% | **76.9 ± 1.4%** |
| Real test plate acc @0.50 | 69.6 ± 1.4% [70.0, 68.0, 70.7] | 74.4 ± 1.0% | **76.2 ± 1.7%** |
| Real test CER @0.50 | 6.2% | 4.9% | **4.7%** |
| Synthetic fancy plates read (250) | 0.4% | 2.3% | **57.1%** |
| Synthetic standard plates read (436) | 5.0% | 33.3% | **92.0%** |

Differences on real test (95% CI, bootstrap over 98 plate numbers, seed-averaged):

| Comparison | conf 0.50 | conf 0.40 |
|---|---|---|
| Old baseline → matched baseline | +0.2 [−1.9, +2.3] | +0.7 [−1.7, +3.2] |
| Matched baseline → + pretraining | **+4.9 [+1.0, +8.9]** | **+6.7 [+2.8, +10.8]** |
| Matched baseline → + pretraining and mixing | **+6.7 [+2.4, +11.4]** | **+7.1 [+2.1, +12.4]** |
| + pretraining → + mixing | +1.8 [−1.3, +5.1] | +0.4 [−3.0, +3.9] |

### Conclusions
- **The baseline was not undertrained.** Doubling its steps changed almost nothing, and its best epochs were 72, 52 and 78 of at most 100. The concern raised in 4b is resolved.
- **Synthetic pretraining improves real-plate reading** by about 5 points at equal steps. Extra steps help the pretrained model but not the baseline.
- **Mixing prevents forgetting** of other plate designs. Its extra effect on real Punjab plates is not demonstrated.

### Caveats
- All pretrained models share one pretraining run, so pretraining variance is not measured.
- One dataset, almost all Punjab, 98 distinct test plates, now used for five models. Confirm on an independent test set.
- Fancy and other-province scores are on synthetic plates from the training generator.

## Experiment 5: independent real test set, testset_v1 (2026-12-23)

**The strongest evidence so far.** 296 real plates from six Roboflow sets the models never trained on. Scripts: `scripts/build_testset.py`, `scripts/eval_testset.py`, `scripts/compare_testset.py`. Confidence fixed at 0.50 in advance; nothing was tuned on this set.

**How it was built**
- 400 crops (at least 60 px wide), sampled evenly across sources. Augmented copies, near-duplicates and photos matching PR-LPCD were removed. **632 crops in `pk_burhan_khan` matched PR-LPCD photos**, so the two datasets overlap heavily.
- Drafts were read by an AI assistant (Claude), not by a model under test. The project author reviewed the 340 non-repeat plates: 317 readable, 23 unreadable.
- A second look removed 16 more before any model was scored (`exclusions.csv`): 3 foreign plates, 1 drawing, 8 cut off, 4 with a disputed reading. After removing 2 PR-LPCD numbers and 3 repeats, 296 remain. Scoring every readable label instead (312 plates, seed 0) gives 21.2 / 34.9 / 48.1%, so the exclusions do not drive the result.

**Plates read exactly** (mean ± sd over 3 seeds; matched steps, as in 4c)

| Group | n | Synthetic only | Real only | + pretraining | + pretraining and mixing |
|---|---|---|---|---|---|
| **All** | 296 | 24.7% | 21.8 ± 1.9% | 37.7 ± 3.1% | **47.4 ± 2.8%** |
| Punjab | 165 | 21.2% | 34.1 ± 2.1% | 54.5 ± 6.6% | 54.9 ± 2.5% |
| Sindh | 55 | 32.7% | 7.3 ± 1.8% | 15.8 ± 1.0% | **36.4 ± 3.6%** |
| Islamabad | 44 | 31.8% | 5.3 ± 2.6% | 22.0 ± 3.5% | **43.9 ± 5.2%** |
| Fancy | 20 | 10.0% | 1.7 ± 2.9% | 0.0% | **21.7 ± 7.6%** |
| CER, all | 296 | 34.1% | 36.6% | 29.1% | **22.3%** |

Balochistan (6), KP (2) and unknown province (4) are too few to report separately.

**Differences in points** (95% bootstrap CI over plates, seed-averaged)

| Group | Real only → + pretraining | Real only → + both | Pretraining → + mixing |
|---|---|---|---|
| All | +15.9 [12.2, 19.6] | **+25.6 [20.9, 30.2]** | **+9.7 [6.1, 13.5]** |
| Punjab | +20.4 [14.9, 26.1] | +20.8 [14.9, 26.9] | +0.4 [−3.4, 4.2] |
| All non-Punjab standard (111) | +12.3 [7.2, 18.0] | +33.6 [25.5, 41.4] | +21.3 [15.0, 28.2] |
| Fancy (20) | −1.7 [−5.0, 0.0] | +20.0 [6.7, 35.0] | +21.7 [8.3, 36.7] |

### Conclusions
- **Synthetic data more than doubles exact reading on new sources** (21.8% → 47.4%), a far larger gain than on the PR-LPCD test split (+6.7).
- **Mixing helps on real non-Punjab and fancy plates**, not only synthetic ones. On Punjab it adds nothing, as in 4b and 4c.
- **All models drop sharply on new sources** (the best from 76.2% to 47.4%). Within-dataset scores overstate real-world accuracy, in line with Laroca et al. (2022).

### Fancy-plate classifier on real photos
It flags **7 of 20 real fancy plates (35%)** and raises 27 false alarms on 276 standard ones (10%, of which 11 are Sindh plates). On synthetic plates it scored 99.8% and 0%. **It does not transfer to real photos and is not usable yet.**

### Caveats
- Roboflow stretched every photo to 640×640, so plates look narrower than in training. One source (`pk_salma_lpd`) is tightly cropped and randomly cut: the best model reads only 8 of 56 there. As an exploratory check, widening crops by 1.5 left the seed-0 best model at 48.6% overall (49.3% before) but raised that source from 9 to 15 of 56. Not used for the results above.
- `pk_malik_kashif` is greyscale with altered exposure.
- One reviewer, who saw the drafts, so some anchoring is possible. The fancy and province labels are partly judgement.
- `pk_burhan_khan` shares its origin with PR-LPCD, so its remaining 44 plates are less independent. Only 20 fancy plates.

## Experiment 6 (part 1): second real test set, testset_v2 (2026-12-23)

**Purpose:** a fair judge for the redrawn templates, because problems seen while labelling testset_v1 prompted the redraw. The templates were designed only from crops in neither test set. This part covers the existing models; part 2 below scores the models trained on the new templates.

**How it was built:** 300 crops, 60 from each of five sources (`pk_joe` was used up). Hidden before review: 74 plate numbers already in testset_v1, 4 in PR-LPCD, 17 repeats. The author checked 204 of the remaining 205: 191 marked readable. 17 of those were removed before any model was scored (`exclusions.csv`): 5 foreign plates, 7 cut off, 5 with an unreadable year. **174 remain.** Confidence fixed at 0.50.

**Plates read exactly** (mean ± sd over 3 seeds)

| Group | n | Synthetic only | Real only | + pretraining | + pretraining and mixing |
|---|---|---|---|---|---|
| **All** | 174 | 24.1% | 21.3 ± 1.5% | 32.8 ± 0.6% | **42.9 ± 0.9%** |
| Punjab | 89 | 19.1% | 35.2 ± 2.6% | 44.2 ± 2.3% | 46.8 ± 1.7% |
| Sindh | 36 | 36.1% | 10.2 ± 3.2% | 25.0 ± 2.8% | **50.0 ± 2.8%** |
| Islamabad | 18 | 33.3% | 3.7 ± 3.2% | 27.8 ± 9.6% | **44.4%** |
| Fancy | 26 | 19.2% | 5.1 ± 2.2% | 10.3 ± 2.2% | **23.1%** |
| CER, all | 174 | 39.4% | 41.8% | 35.2% | **27.2%** |

**Differences in points** (95% bootstrap CI over plates): real only → + both **+21.6 [15.9, 27.6]**; pretraining → + mixing +10.2 [5.9, 14.6], of which Punjab +2.6 [−1.9, 7.1] and non-Punjab standard (59) +20.3 [12.4, 29.9].

- **Experiment 5 replicates:** synthetic data doubles exact reading, and mixing helps mainly outside Punjab.
- **The fancy classifier fails again:** 8 of 26 caught, 21 false alarms on 148 standard plates.
- **Not independent sources:** the same five datasets as testset_v1, with different plate numbers. The caveats of Experiment 5 apply.

## Experiment 6 (part 2): retraining with the redrawn templates (2026-12-23)

**Setup:** `scripts/exp_templates_v3.sh`. Same plate counts (5,000 pretraining, 420 real + 420 synthetic mixed), settings and 3 fine-tuning seeds as the previous best model ("+ pretraining and mixing"). Only the synthetic plates differ: redrawn templates **and** harder photo effects, changed together.

**Plates read exactly** (mean ± sd over 3 seeds, confidence 0.50)

| Group | Old templates | Redrawn templates | Difference, points (95% bootstrap CI over plates) |
|---|---|---|---|
| **testset_v2, all (174): the fair test** | 42.9 ± 0.9% | **46.7 ± 1.4%** | **+3.8 [0.0, 7.7]** |
| v2 Punjab (89) | 46.8 ± 1.7% | 52.1 ± 1.7% | +5.2 [0.0, 10.5] |
| v2 Sindh (36) | 50.0 ± 2.8% | 54.6 ± 1.6% | +4.6 [−6.5, 16.7] |
| v2 Islamabad (18) | 44.4 ± 0.0% | 44.4 ± 5.6% | 0 |
| v2 fancy (26) | 23.1 ± 0.0% | 24.4 ± 2.2% | +1.3 [−5.1, 9.0] |
| testset_v1, all (296): optimistic | 47.4 ± 2.8% | 55.5 ± 1.9% | +8.1 [4.6, 11.7] |
| PR-LPCD test (150 images) | 76.2% | 77.3% | not tested |

CER: v2 27.2% → 25.8%; v1 22.3% → 20.2%. Synthetic-only model: v2 24.1% → 31.6%; v1 24.7% → 34.1% (one run each). Against real plates only, the redrawn version gains +25.5 [19.0, 32.0] on v2.

- **Probably a small gain, not proven.** On v2 the interval touches zero.
- **Do not quote the v1 gain as the effect.** Problems seen while labelling v1 prompted the redraw, so v1 favours the new templates.
- **No visible gain on Islamabad or fancy plates**, although both were redrawn; the groups are small.
- **Cause not separated:** templates and photo effects changed together, and each version has a single pretraining run.

**Fancy classifier, retrained** (flagged at its default threshold)

| Real plates | Old | Retrained |
|---|---|---|
| v2 fancy caught | 8/26 | 15/26 |
| v2 false alarms | 21/148 | 10/148 |
| v1 fancy caught | 7/20 | 9/20 |
| v1 false alarms | 27/276 | 18/276 |

Better on both sets, but it still misses about half of the real fancy plates.
