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
