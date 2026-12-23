# PK-ALPR: reading Pakistani licence plates with synthetic data

Synthetic training plates more than double exact plate reading on **real photos from six other datasets, from 21.8% to 47.4%** (296 plates, 3 seeds, 95% CI of the gain: +20.9 to +30.2 points). On held-out plates from the training dataset the gain is 69.6% → 76.2%.

**[Demo notebook](notebooks/demo.ipynb)** (opens in the browser, no install) · **[Trained model](https://github.com/Muzz698/pk-alpr/releases/tag/v0.1.0)** (5 MB)

![Synthetic plates with exact character boxes](experiments/synth/preview_clean.jpg)

*Generated plates with their automatic character labels. All plate numbers are random.*

## Results

YOLO11n character detector. A plate counts as correct only if **every character** is right. All three models use the same number of steps per epoch; values are means over 3 seeds at confidence 0.5.

**Real photos from sources never used in training** (human-reviewed labels)

| Plates read fully correctly | Real plates only | + synthetic pretraining | + pretraining and mixing |
|---|---|---|---|
| **All (296)** | 21.8% | 37.7% | **47.4%** |
| Punjab (165) | 34.1% | 54.5% | 54.9% |
| Sindh (55) | 7.3% | 15.8% | **36.4%** |
| Islamabad (44) | 5.3% | 22.0% | **43.9%** |
| Fancy lettering (20) | 1.7% | 0.0% | **21.7%** |

A second set of 174 other plates from five of those sources gives the same picture: 21.3% → 32.8% → **42.9%** (gain +21.6 points, 95% CI +15.9 to +27.6).

**Redrawn templates (latest):** retraining with templates redrawn from real photos reads **46.7%** of that second set, against 42.9% before (+3.8 points, 95% CI 0.0 to +7.7, so probably a small gain but not proven). The tables here, the notebook and model v0.1.0 use the earlier templates; the retrained model is [v0.2.0](https://github.com/Muzz698/pk-alpr/releases/tag/v0.2.0).

**Held-out plates from the training dataset, and synthetic plates**

| Plates read fully correctly | Real plates only | + synthetic pretraining | + pretraining and mixing |
|---|---|---|---|
| Real test plates (150 images, 98 plates) | 69.6% | 74.4% | **76.2%** |
| Synthetic standard plates, 10 designs (436) | 5.0% | 33.3% | **92.0%** |
| Synthetic fancy plates (250) | 0.4% | 2.3% | **57.1%** |

**What I found**
- **The public dataset's split leaks.** In PR-LPCD, 65 of 150 validation images show a plate that is also in train. My first baseline scored 73% on the full split but only 57% on its unseen plates. All results above use a new split grouped by plate number.
- **Synthetic pretraining helps on real plates.** A baseline with doubled steps did not improve, so the gain is not just longer training.
- **Fine-tuning on one province causes forgetting.** Reading of other designs drops from 97% to 33–41%. Mixing synthetic plates into fine-tuning restores it to 92%, but its extra effect on real Punjab plates is not significant. On real Sindh, Islamabad and fancy plates it adds about 21 points.
- **Accuracy drops sharply on new sources** (76% → 47% for the best model), so within-dataset scores overstate real-world performance.
- **Fancy-plate classifier:** trained only on synthetic plates, it flags 499 of 500 synthetic fancy plates but only 7 of 20 real ones, with 10% false alarms on new sources. Retrained on the redrawn templates it catches 24 of 46 real ones across both test sets, with 7% false alarms: better, but still not reliable.

Full log, including failed ideas and corrections: [docs/EVALUATION.md](docs/EVALUATION.md). Related work: [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md).

## Limits

- 43–47% on new photos is not ready for real use. Those photos were squashed to squares by their host, and many plates are small or blurred.
- The new-source test set has one reviewer, who corrected AI-drafted readings, and only 20 fancy, 6 Balochistan and 2 KP plates. One of its six datasets overlaps heavily with PR-LPCD; matching photos and plate numbers were removed.
- The PR-LPCD test split is small (98 different plates) and was used to compare five models.
- All pretrained models share one pretraining run.
- The templates were redrawn from real photos on 2026-12-23, after the results above were produced. Those results used the earlier templates (commit `154e8e3`); models trained on the new ones are compared in Experiment 6 of the evaluation log. Gilgit-Baltistan still comes from a text description only.
- Input is a cropped plate. Finding plates in a full road image is not built yet.

## How it works

1. **Generate:** `src/pkalpr/data/synth.py` draws 14 plate types with exact character boxes, then adds perspective, squashing, blur, glare, shadow, dirt and compression.
2. **Pretrain** YOLO11n on 5,000 synthetic plates.
3. **Fine-tune** on 420 real plates mixed with 420 synthetic ones.
4. **Decode** the detected characters into rows, giving the plate text.

## Reproduce

To try the trained model, download `pkalpr_yolo11n.pt` from the [release](https://github.com/Muzz698/pk-alpr/releases/tag/v0.1.0) into `models/` and open `notebooks/demo.ipynb`.

To retrain, run everything from the project root. Check out commit `154e8e3` first to use the templates behind the results above. The experiments were run on an Apple M1 Pro (`--device mps`). The generator uses macOS system fonts, so other systems will need font changes.

```bash
uv sync
brew install fribidi          # Urdu text shaping, used by some templates
```

1. **Real data:** download [P-LPCD from Zenodo](https://doi.org/10.5281/zenodo.17182320) and unpack it so that `data/raw/p_lpcd/P-LPCD/PR-LPCD/images` exists.
2. **Starting weights:** put Ultralytics' `yolo11n.pt` in `weights/`.
3. **Run:**

```bash
uv run python scripts/generate_synthetic.py --preview 20       # look at the plates
scripts/exp_grouped.sh                                         # split, pretraining, first models, classifier
scripts/exp_mixed.sh                                           # + pretraining and mixing
SET=real_x2 NAME=ctrl scripts/exp_mixed.sh                     # + pretraining only, matched steps
SET=real_x2 NAME=base2 INIT=weights/yolo11n.pt scripts/exp_mixed.sh   # real only, matched steps
uv run python scripts/compare_grouped.py                       # tables and confidence intervals
# new-source test set (free Roboflow key in .env): download_data.py, build_testset.py, eval_testset.py, compare_testset.py
```

## Layout

```
configs/          plate templates, dataset registry
data/raw/         one folder per source dataset (images are not in git)
docs/             evaluation log, literature review
experiments/      previews; training runs stay local
notebooks/        demo notebook
scripts/          data, training, evaluation
src/pkalpr/       synthetic plate generator
```

## Next

- [x] Independent real test set from six other sources (296 plates)
- [x] Second real test set (174 plates)
- [x] Redraw the templates from real photos, with realistic fancy styles
- [x] Retrain and score with the redrawn templates
- [ ] Plate detector for full road images
- [ ] INT8 / ONNX export and speed study
- [ ] Demo API

## Data and licence

- **Code:** [MIT](LICENSE). It depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; check its terms before commercial use.
- **Trained model:** made with Ultralytics YOLO11, so its AGPL-3.0 terms apply. Trained on P-LPCD (below) and synthetic plates.
- **Real plates:** P-LPCD, Rafi, Buhary & Khan (2025), CC BY 4.0, [doi:10.5281/zenodo.17182320](https://doi.org/10.5281/zenodo.17182320). Not redistributed here.
- **New-source test photos:** six Roboflow Universe sets, CC BY 4.0, listed with links in [configs/datasets.yaml](configs/datasets.yaml). Not redistributed here.
