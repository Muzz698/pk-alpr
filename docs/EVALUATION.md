# Evaluation Log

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
