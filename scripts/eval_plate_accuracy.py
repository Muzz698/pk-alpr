"""Plate-level evaluation of a character detector.

Turns character boxes into a plate string (rows top to bottom, characters left to right, the
"PUNJAB" word dropped) for both ground truth and predictions, then reports:
  - plate exact-match accuracy  (the number that matters for tolling / ANPR)
  - character error rate (CER)  (Levenshtein distance / ground-truth length)
  - accuracy split by plate length and by number of rows (1-row vs 2-row plates)
and writes every wrong plate to a CSV for failure analysis.

    uv run python scripts/eval_plate_accuracy.py --weights experiments/runs/char_baseline_yolo11n/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SKIP = {"PUNJAB", "HEADER", "URDU"}  # header words are not part of the registration number


def decode(boxes: list[tuple[str, float, float, float, float]]) -> tuple[str, int]:
    """boxes: (char, cx, cy, w, h) in any consistent units. Returns (text, n_rows)."""
    boxes = [b for b in boxes if b[0] not in SKIP]
    if not boxes:
        return "", 0
    hs = sorted(b[4] for b in boxes)
    med_h = hs[-1 - len(hs) // 4]  # upper-quartile height = full-size characters
    big = [b for b in boxes if b[4] >= 0.7 * med_h]
    small = [b for b in boxes if b[4] < 0.7 * med_h]
    rows: list[list] = []
    for b in sorted(big, key=lambda b: b[2]):
        if rows and abs(b[2] - sum(x[2] for x in rows[-1]) / len(rows[-1])) < 0.6 * med_h:
            rows[-1].append(b)
        else:
            rows.append([b])
    # Small glyphs (year superscript, suffix letter) join the full-size row they overlap vertically.
    for b in small:
        best, best_ov = None, 0.0
        for r in rows:
            top = min(x[2] - x[4] / 2 for x in r)
            bot = max(x[2] + x[4] / 2 for x in r)
            ov = min(bot, b[2] + b[4] / 2) - max(top, b[2] - b[4] / 2)
            if ov > best_ov:
                best, best_ov = r, ov
        if best is None:
            rows.append([b])
        else:
            best.append(b)
    rows.sort(key=lambda r: sum(x[2] for x in r) / len(r))
    text = "".join("".join(c[0] for c in sorted(r, key=lambda c: c[1])) for r in rows)
    return text, len(rows)


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/raw/p_lpcd/data.yaml"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    names = cfg["names"]
    img_dir = Path(cfg["path"]) / cfg[args.split]
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    out_dir = Path(args.out) if args.out else Path(args.weights).parents[1] / "plate_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    n = correct = edits = gt_chars = 0
    by_len, by_rows = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    wrong = []
    for res in model.predict([str(p) for p in images], imgsz=args.imgsz, conf=args.conf,
                             device=args.device, stream=True, verbose=False):
        img = Path(res.path)
        lbl = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
        gt_boxes = []
        for line in lbl.read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = line.split()[:5]
                gt_boxes.append((names[int(c)], float(cx), float(cy), float(w), float(h)))
        pred_boxes = [(names[int(c)], *map(float, xywh))
                      for c, xywh in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist())]
        gt, rows = decode(gt_boxes)
        pred, _ = decode(pred_boxes)
        ok = gt == pred
        d = levenshtein(gt, pred)
        n += 1; correct += ok; edits += d; gt_chars += len(gt)
        by_len[len(gt)][0] += ok; by_len[len(gt)][1] += 1
        by_rows[rows][0] += ok; by_rows[rows][1] += 1
        if not ok:
            wrong.append({"image": img.name, "gt": gt, "pred": pred, "edits": d, "rows": rows})

    summary = {
        "weights": args.weights, "split": args.split, "conf": args.conf, "plates": n,
        "plate_accuracy": round(correct / n, 4),
        "cer": round(edits / max(gt_chars, 1), 4),
        "by_rows": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_rows.items())},
        "by_length": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_len.items())},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "gt", "pred", "edits", "rows"])
        w.writeheader(); w.writerows(sorted(wrong, key=lambda r: -r["edits"]))
    print(json.dumps(summary, indent=2))
    print(f"{len(wrong)} wrong plates -> {out_dir / 'errors.csv'}")


if __name__ == "__main__":
    main()
