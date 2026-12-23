"""Score models on the human-reviewed test set made by scripts/build_testset.py.

Reports plate accuracy with a 95% bootstrap interval, CER, and accuracy per source. Excluded and
counted: unreadable or unreviewed plates, plates whose number also occurs in PR-LPCD (seen in
training), and repeats of a plate number already in the set.

    uv run python scripts/eval_testset.py --weights A/best.pt B/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from eval_plate_accuracy import decode, levenshtein
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def pr_lpcd_texts() -> set[str]:
    cfg = yaml.safe_load((ROOT / "data/raw/p_lpcd/data.yaml").read_text())
    texts = set()
    for p in (Path(cfg["path"]) / "labels").glob("*/*.txt"):
        rows = [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
        texts.add(decode([(cfg["names"][int(r[0])], *map(float, r[1:5])) for r in rows])[0])
    if not texts:
        raise SystemExit("PR-LPCD labels not found; cannot exclude plates seen in training.")
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--set", default=str(ROOT / "data/processed/testset_v1"))
    ap.add_argument("--conf", type=float, default=0.5)  # fixed in advance; do not tune on this set
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=str(ROOT / "experiments/testset_v1_results.json"))
    ap.add_argument("--as-labelled", action="store_true", help="ignore exclusions.csv and score every readable label")
    ap.add_argument("--stretch", type=float, default=1.0, help="widen crops first (exploratory; sources were squashed)")
    a = ap.parse_args()

    root = Path(a.set)
    man = {r["file"]: r["source"] for r in csv.DictReader(open(root / "manifest.csv"))}
    if not (root / "labels.csv").exists():
        raise SystemExit("No labels.csv yet: review the plates first (build_testset.py review).")
    lab = list(csv.DictReader(open(root / "labels.csv")))
    known, gt, n_known, n_rep = pr_lpcd_texts(), {}, 0, 0
    ex = root / "exclusions.csv"  # second-look removals, fixed before any model was scored
    drop = {r["file"] for r in csv.DictReader(open(ex))} if ex.exists() and not a.as_labelled else set()
    readable = [r for r in lab if r["status"] == "ok" and r["file"] not in drop]
    group = {r["file"]: ("fancy" if r.get("fancy") == "1" else r.get("province") or "Unknown") for r in lab}
    for r in readable:
        if r["text"] in known:
            n_known += 1
        elif r["text"] in gt.values():
            n_rep += 1
        else:
            gt[r["file"]] = r["text"]
    if not gt:
        raise SystemExit("No readable reviewed plates.")
    print(f"{len(gt)} scored, {len(lab) - len(readable)} unreadable or excluded, "
          f"{n_known} also in PR-LPCD, {n_rep} repeats, {len(man) - len(lab)} not reviewed")

    rng, results = np.random.default_rng(0), []
    for w in a.weights:
        model, ok, preds, edits, src, grp = YOLO(w), [], {}, 0, defaultdict(list), defaultdict(list)
        for f, text in gt.items():
            im = cv2.imread(str(root / "images" / f))
            im = cv2.resize(im, None, fx=a.stretch, fy=1) if a.stretch != 1 else im
            r = model.predict(im, imgsz=512, conf=a.conf, device=a.device, verbose=False)[0]
            pred = decode([(r.names[int(c)], *b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())])[0]
            preds[f] = pred; ok.append(pred == text); edits += levenshtein(text, pred); src[man[f]].append(pred == text)
            grp[group[f]].append(pred == text)
        boot = rng.choice(np.array(ok, float), (5000, len(ok))).mean(1)
        results.append({"weights": w, "conf": a.conf, "plates": len(ok), "plate_accuracy": round(float(np.mean(ok)), 4),
                        "ci95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
                        "cer": round(edits / sum(map(len, gt.values())), 4),
                        "by_source": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(src.items())},
                        "by_group": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(grp.items())}, "preds": preds})
        print(json.dumps({k: v for k, v in results[-1].items() if k != "preds"}))
    Path(a.out).write_text(json.dumps({"truth": gt, "group": {f: group[f] for f in gt}, "results": results}, indent=1))


if __name__ == "__main__":
    main()
