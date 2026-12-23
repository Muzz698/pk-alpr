"""Compare the models on the independent real test set: mean ± sd over seeds, bootstrap CIs over plates,
accuracy per province, and the fancy-plate classifier. Reads the JSON written by eval_testset.py.

    uv run python scripts/compare_testset.py experiments/testset_v1_results.json
"""

import json
import random
import statistics as st
import sys
from pathlib import Path

import cv2
from train_fancy_classifier import square

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"base2": "real only", "ctrl": "+ pretraining", "mix": "+ pretraining and mixing"}

d = json.loads(Path(sys.argv[1]).read_text())
truth, group = d["truth"], d["group"]
hit = {Path(r["weights"]).parents[1].name: {f: p == truth[f] for f, p in r["preds"].items()} for r in d["results"]}
cer = {Path(r["weights"]).parents[1].name: 100 * r["cer"] for r in d["results"]}
groups = {"all": list(truth), **{g: [f for f in truth if group[f] == g] for g in sorted(set(group.values()))}}
groups["non-Punjab standard"] = [f for f in truth if group[f] not in ("Punjab", "fancy")]


def score(m, files):
    """Per-plate fraction of seeds that read the plate correctly."""
    return [st.mean(hit[f"g_{m}_s{s}"][f] for s in range(3)) for f in files]


def ci(v, rng):
    b = sorted(st.mean(rng.choices(v, k=len(v))) for _ in range(4000))
    return f"{100 * st.mean(v):+.1f} [{100 * b[100]:+.1f}, {100 * b[3900]:+.1f}]"


for g, files in groups.items():
    print(f"## {g} (n={len(files)})  synthetic only {100 * st.mean(hit['g_pretrain'][f] for f in files):.1f}%")
    for m, label in MODELS.items():
        seeds = [100 * st.mean(hit[f"g_{m}_s{s}"][f] for f in files) for s in range(3)]
        extra = f"  CER {st.mean(cer[f'g_{m}_s{s}'] for s in range(3)):.1f}%" if g == "all" else ""
        print(f"  {label:26} {st.mean(seeds):5.1f} ± {st.stdev(seeds):.1f}{extra}")
    if len(files) >= 20:
        rng = random.Random(0)
        for a, b in (("base2", "ctrl"), ("base2", "mix"), ("ctrl", "mix")):
            print(f"    {a}->{b}: {ci([y - x for x, y in zip(score(a, files), score(b, files))], rng)}")

from ultralytics import YOLO  # noqa: E402

model = YOLO(ROOT / "experiments/runs/fancy_cls_yolo11n/weights/best.pt")
flag = {}
for f in truth:
    r = model.predict(square(cv2.imread(str(ROOT / "data/processed/testset_v1/images" / f))), imgsz=224, device="cpu", verbose=False)[0]
    flag[f] = r.names[r.probs.top1] == "fancy"
print("## fancy classifier: flagged / plates")
for g, files in groups.items():
    print(f"  {g:22} {sum(flag[f] for f in files)}/{len(files)}")
