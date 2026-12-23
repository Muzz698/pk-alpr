# PK-ALPR: reading Pakistani licence plates with synthetic data

Synthetic training plates raise exact plate reading on **unseen real plates from 69.6% to 76.2%** (3 seeds, 95% CI of the gain: +2.4 to +11.4 points). Mixing them into fine-tuning also stops the model forgetting other plate designs.

![Synthetic plates with exact character boxes](experiments/synth/preview_clean.jpg)

*Generated plates with their automatic character labels. All plate numbers are random.*

## Results

YOLO11n character detector. A plate counts as correct only if **every character** is right. All three models use the same number of steps per epoch; values are means over 3 seeds at confidence 0.5.

| Plates read fully correctly | Real plates only | + synthetic pretraining | + pretraining and mixing |
|---|---|---|---|
| Real test plates (150 images, 98 plates) | 69.6% | 74.4% | **76.2%** |
| Gain over real only (95% CI) | – | +4.9 (+1.0 to +8.9) | **+6.7 (+2.4 to +11.4)** |
| Synthetic standard plates, 10 designs (436) | 5.0% | 33.3% | **92.0%** |
| Synthetic fancy plates (250) | 0.4% | 2.3% | **57.1%** |

**What I found**
- **The public dataset's split leaks.** In PR-LPCD, 65 of 150 validation images show a plate that is also in train. My first baseline scored 73% on the full split but only 57% on its unseen plates. All results above use a new split grouped by plate number.
- **Synthetic pretraining helps on real plates.** A baseline with doubled steps did not improve, so the gain is not just longer training.
- **Fine-tuning on one province causes forgetting.** Reading of other designs drops from 97% to 33–41%. Mixing synthetic plates into fine-tuning restores it to 92%, but its extra effect on real Punjab plates is not significant.
- **Fancy-plate classifier:** trained only on synthetic plates, it flags 499 of 500 synthetic fancy plates in unseen fonts, with 2 false alarms on 650 real standard plates.

Full log, including failed ideas and corrections: [docs/EVALUATION.md](docs/EVALUATION.md). Related work: [docs/LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md).

## Limits

- The real test set is small (98 different plates), almost all from Punjab, and was used to compare five models.
- All pretrained models share one pretraining run.
- Fancy and non-Punjab scores are on **synthetic** plates from the training generator. Accuracy on real ones is unknown.
- Only the Punjab templates are checked against real plates. The others are approximations (`verified: false` in `configs/plate_templates.yaml`), redrawn from single illustrations; Gilgit-Baltistan comes from a text description only.
- Input is a cropped plate. Finding plates in a full road image is not built yet.

## How it works

1. **Generate:** `src/pkalpr/data/synth.py` draws 11 plate types with exact character boxes, then adds perspective, blur, glare, shadow, dirt and compression.
2. **Pretrain** YOLO11n on 5,000 synthetic plates.
3. **Fine-tune** on 420 real plates mixed with 420 synthetic ones.
4. **Decode** the detected characters into rows, giving the plate text.

## Reproduce

Run everything from the project root. The experiments were run on an Apple M1 Pro (`--device mps`). The generator uses macOS system fonts, so other systems will need font changes.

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
```

## Layout

```
configs/          plate templates, dataset registry
data/raw/         one folder per source dataset (images are not in git)
docs/             evaluation log, literature review
experiments/      previews; training runs stay local
scripts/          data, training, evaluation
src/pkalpr/       synthetic plate generator
```

## Next

- [ ] Independent real test set from other sources (tooling ready: `scripts/build_testset.py`, `scripts/eval_testset.py`)
- [ ] Check non-Punjab templates and the fancy classifier against real photos
- [ ] Plate detector for full road images
- [ ] INT8 / ONNX export and speed study
- [ ] Demo API

## Data and licence

- **Code:** [MIT](LICENSE). It depends on [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; check its terms before commercial use.
- **Real plates:** P-LPCD, Rafi, Buhary & Khan (2025), CC BY 4.0, [doi:10.5281/zenodo.17182320](https://doi.org/10.5281/zenodo.17182320). Not redistributed here.
