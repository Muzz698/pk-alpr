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

## Roadmap

- [x] Literature review
- [ ] Data: download, verify, de-duplicate across sources
- [ ] Stage 1: plate detector baseline + leave-one-dataset-out evaluation
- [ ] Collect and label our own bilingual set
- [ ] Stage 2: OCR (Latin + Urdu)
- [ ] Stage 3: tracking and speed estimation
- [ ] Stage 4: ONNX/TensorRT + INT8 study
- [ ] Stage 5: FastAPI + Docker + MLflow
- [ ] Paper draft
