"""Compare the models on the independent real test set: mean ± sd over seeds, bootstrap CIs over plates,
accuracy per province, and the fancy-plate classifier. Reads the JSON written by eval_testset.py.

    uv run python scripts/compare_testset.py experiments/testset_v1_results.json
    uv run python scripts/compare_testset.py old.json new.json --set data/processed/testset_v2 --classifier fancy_cls3

Several result files of the same test set are merged. Models that were not scored are left out.
"""

import argparse
import json
import random
import statistics as st
from pathlib import Path

import cv2
from train_fancy_classifier import square

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"base2": "real only", "ctrl": "+ pretraining", "mix": "+ pretraining and mixing",
          "mix3": "same, redrawn templates"}
PAIRS = (("base2", "ctrl"), ("base2", "mix"), ("ctrl", "mix"), ("mix", "mix3"), ("base2", "mix3"))

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="+")
ap.add_argument("--set", default="data/processed/testset_v1")
ap.add_argument("--classifier", default="fancy_cls_yolo11n")
a = ap.parse_args()
d, *more = (json.loads(Path(p).read_text()) for p in a.results)
for m in more:
    assert m["truth"] == d["truth"] and m["group"] == d["group"], "result files come from different labels"
    d["results"] += m["results"]
truth, group = d["truth"], d["group"]
hit = {Path(r["weights"]).parents[1].name: {f: p == truth[f] for f, p in r["preds"].items()} for r in d["results"]}
cer = {Path(r["weights"]).parents[1].name: 100 * r["cer"] for r in d["results"]}
MODELS = {m: x for m, x in MODELS.items() if f"g_{m}_s0" in hit}
groups = {"all": list(truth), **{g: [f for f in truth if group[f] == g] for g in sorted(set(group.values()))}}
groups["non-Punjab standard"] = [f for f in truth if group[f] not in ("Punjab", "fancy")]


def score(m, files):
    """Per-plate fraction of seeds that read the plate correctly."""
    return [st.mean(hit[f"g_{m}_s{s}"][f] for s in range(3)) for f in files]


def ci(v, rng):
    b = sorted(st.mean(rng.choices(v, k=len(v))) for _ in range(4000))
    return f"{100 * st.mean(v):+.1f} [{100 * b[100]:+.1f}, {100 * b[3900]:+.1f}]"


for g, files in groups.items():
    syn = "  ".join(f"{k} {100 * st.mean(hit[k][f] for f in files):.1f}%" for k in ("g_pretrain", "g_pretrain3") if k in hit)
    print(f"## {g} (n={len(files)})  synthetic only: {syn}")
    for m, label in MODELS.items():
        seeds = [100 * st.mean(hit[f"g_{m}_s{s}"][f] for f in files) for s in range(3)]
        extra = f"  CER {st.mean(cer[f'g_{m}_s{s}'] for s in range(3)):.1f}%" if g == "all" else ""
        print(f"  {label:26} {st.mean(seeds):5.1f} ± {st.stdev(seeds):.1f}{extra}")
    if len(files) >= 20:
        rng = random.Random(0)
        for x, y in PAIRS:
            if x in MODELS and y in MODELS:
                print(f"    {x}->{y}: {ci([q - p for p, q in zip(score(x, files), score(y, files))], rng)}")

from ultralytics import YOLO  # noqa: E402

model = YOLO(ROOT / "experiments/runs" / a.classifier / "weights/best.pt")
flag = {}
for f in truth:
    r = model.predict(square(cv2.imread(str(ROOT / a.set / "images" / f))), imgsz=224, device="cpu", verbose=False)[0]
    flag[f] = r.names[r.probs.top1] == "fancy"
print("## fancy classifier: flagged / plates")
for g, files in groups.items():
    print(f"  {g:22} {sum(flag[f] for f in files)}/{len(files)}")
