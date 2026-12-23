# PK-ALPR — Highway Vehicle Intelligence for Pakistan

A research and engineering project with two goals:

1. **Research:** a bilingual (Urdu + English) Pakistani license-plate benchmark with a cross-dataset study, synthetic-plate domain adaptation and a study of how INT8 compression affects Urdu OCR on edge devices. See [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) for the gaps this fills.
2. **System:** real-time vehicle detection, tracking, plate reading and speed estimation from highway or CCTV video, served with FastAPI.

## Layout

```
configs/        dataset registry, training configs
data/raw/       one folder per source dataset (kept separate for leave-one-dataset-out)
docs/           literature review, evaluation notes
scripts/        download and verify data
src/pkalpr/     data, detection, tracking, ocr, speed, serving, eval
experiments/    MLflow runs and results
paper/          LaTeX draft
```

## Quick start

```bash
uv sync
# put ROBOFLOW_API_KEY=... in .env     # free key: https://app.roboflow.com/settings/api
uv run python scripts/download_data.py --only pk_joe   # 42-image smoke test
uv run python scripts/download_data.py                 # all ~4.4k images
uv run python scripts/verify_data.py
```

## Data status

| Source | Images | Labels | License |
|---|---|---|---|
| **P-LPCD / PR-LPCD (downloaded ✅)** | 650 real Punjab plates | 5,581 character boxes, 37 classes | CC BY 4.0 |
| P-LPCD / PS-LPCD | 40k synthetic | character boxes | CC BY 4.0. Regenerate locally (Zenodo too slow) |
| 6 Roboflow Universe Pakistani plate sets | ~4,430 | plate boxes only | CC BY 4.0, free account needed |
| DVLPD (COMSATS) | 45 public / 10k on request | vehicle type, plate, characters | ask authors |
| **Our own collection** | target 3k+ | boxes + **Urdu/English text** + province | to release |

None of the public sets has plate-text labels or Urdu, so text labelling is part of the contribution.

## Synthetic plates (no photography needed)

`scripts/generate_synthetic.py` renders plates for Punjab (old 1-row, old 2-row, new), Islamabad, Sindh (white and yellow), KP, Balochistan and motorbikes, with **Urdu province names** in Nastaliq script.
- **Labels:** every character box is the glyph's exact ink box, carried through the perspective warp, so labels are exact.
- **Letters** are drawn uniformly, to counter the Lahore bias in real data.
- **Augmentations:** perspective, rotation, shadow, night and glare, dirt, blur (gaussian and motion), low resolution and JPEG.
- **Classes:** the same ids as PR-LPCD (0–36), plus `HEADER` (37) and `URDU` (38).

```bash
brew install fribidi                                  # needed once, for Urdu text shaping
uv run python scripts/generate_synthetic.py --preview 20          # visual check
uv run python scripts/generate_synthetic.py --n 2000 --out data/processed/synth_v1
```

> ⚠️ Only the Punjab designs are checked against a real reference. The others (`verified: false` in `configs/plate_templates.yaml`) are approximations and must be compared with real photos before publishing. On 2026-12-22 these were redrawn from single drawings or illustrations, not road photos: Islamabad, Sindh (Ajrak and old yellow) and Balochistan. Gilgit-Baltistan was added from a text description only. `synth_v1` and `synth_5k` were generated earlier and still contain the old designs.
>
> The `fancy` template draws random non-standard plates (decorative fonts, odd colours, names). They carry `"fancy": true` in `meta.jsonl`, which marks them as non-standard. `scripts/train_fancy_classifier.py` trains a standard/fancy classifier on synthetic plates; it has not been tested on real fancy plates.

2,000 plates take about 1 minute and 50 MB. All 2,000 labels were checked automatically: each one decodes back to its ground-truth string.

## Roadmap

- [x] Literature review
- [ ] Data: download, verify, de-duplicate across sources
- [x] Character-detector baseline on PR-LPCD (69.3% plate accuracy, 3 seeds, test plates never seen in training; see docs/EVALUATION.md, Experiment 3)
- [x] Synthetic multi-province plate generator with Urdu headers (v1)
- [ ] Verify non-Punjab templates against real photos (the references show no Urdu on Sindh, Balochistan or Islamabad plates; check this before claiming a bilingual benchmark)
- [x] Flag fancy (non-standard) plates: classifier trained on synthetic plates (2/650 false alarms on real standard plates)
- [ ] Test the fancy classifier on real fancy plates
- [x] Train on real and synthetic plates together (prevents forgetting: synthetic fancy plates read 4% → 57%, other standard designs 41% → 92%; real-plate accuracy 76.2%; see Experiment 4)
- [x] Control run with the real plates listed twice: 74.4%, so much of the gain over fine-tuning on real plates once comes from longer training (Experiment 4b)
- [x] Baseline with the same number of training steps: 69.6%, against 74.4% with synthetic pretraining (95% CI of the gain +1.0 to +8.9) and 76.2% with pretraining and mixing (+2.4 to +11.4; Experiment 4c)
- [x] Synthetic pretraining → fine-tune on PR-LPCD (mAP50 0.866 → 0.936; plate accuracy 69.3% → 72.2%, not significant)
- [ ] Stage 1: plate detector baseline + leave-one-dataset-out evaluation
- [ ] Collect and label our own bilingual set
- [ ] Stage 2: OCR (Latin + Urdu)
- [ ] Stage 3: tracking and speed estimation
- [ ] Stage 4: ONNX/TensorRT + INT8 study
- [ ] Stage 5: FastAPI + Docker + MLflow
- [ ] Paper draft
