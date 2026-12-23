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
    a = ap.parse_args()

    root = Path(a.set)
    man = {r["file"]: r["source"] for r in csv.DictReader(open(root / "manifest.csv"))}
    if not (root / "labels.csv").exists():
        raise SystemExit("No labels.csv yet: review the plates first (build_testset.py review).")
    lab = list(csv.DictReader(open(root / "labels.csv")))
    known, gt, n_known, n_rep = pr_lpcd_texts(), {}, 0, 0
    readable = [r for r in lab if r["status"] == "ok"]
    for r in readable:
        if r["text"] in known:
            n_known += 1
        elif r["text"] in gt.values():
            n_rep += 1
        else:
            gt[r["file"]] = r["text"]
    if not gt:
        raise SystemExit("No readable reviewed plates.")
    print(f"{len(gt)} scored, {len(lab) - len(readable)} unreadable, "
          f"{n_known} also in PR-LPCD, {n_rep} repeats, {len(man) - len(lab)} not reviewed")

    rng, results = np.random.default_rng(0), []
    for w in a.weights:
        model, ok, edits, src = YOLO(w), [], 0, defaultdict(list)
        for f, text in gt.items():
            r = model.predict(str(root / "images" / f), imgsz=512, conf=a.conf, device=a.device, verbose=False)[0]
            pred = decode([(r.names[int(c)], *b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())])[0]
            ok.append(pred == text); edits += levenshtein(text, pred); src[man[f]].append(pred == text)
        boot = rng.choice(np.array(ok, float), (5000, len(ok))).mean(1)
        results.append({"weights": w, "conf": a.conf, "plates": len(ok), "plate_accuracy": round(float(np.mean(ok)), 4),
                        "ci95": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
                        "cer": round(edits / sum(map(len, gt.values())), 4),
                        "by_source": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(src.items())}})
        print(json.dumps(results[-1], indent=2))
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
