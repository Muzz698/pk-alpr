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
export ROBOFLOW_API_KEY=...            # free key: https://app.roboflow.com/settings/api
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

> ⚠️ Only the Punjab designs are checked against a real reference. The others (`verified: false` in `configs/plate_templates.yaml`) are approximations and must be compared with real photos before publishing.

2,000 plates take about 1 minute and 50 MB. All 2,000 labels were checked automatically: each one decodes back to its ground-truth string.

## Roadmap

- [x] Literature review
- [ ] Data: download, verify, de-duplicate across sources
- [x] Character-detector baseline on PR-LPCD (72.7% plate accuracy)
- [x] Synthetic multi-province plate generator with Urdu headers (v1)
- [ ] Verify non-Punjab templates against real photos
- [ ] Synthetic pretraining → fine-tune on PR-LPCD (vs. baseline)
- [ ] Stage 1: plate detector baseline + leave-one-dataset-out evaluation
- [ ] Collect and label our own bilingual set
- [ ] Stage 2: OCR (Latin + Urdu)
- [ ] Stage 3: tracking and speed estimation
- [ ] Stage 4: ONNX/TensorRT + INT8 study
- [ ] Stage 5: FastAPI + Docker + MLflow
- [ ] Paper draft
