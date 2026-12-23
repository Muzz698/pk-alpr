"""Do the same plates occur in PR-LPCD train and val? Re-score saved runs on unseen plates only.

    uv run python scripts/check_leakage.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import yaml
from eval_plate_accuracy import decode

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/runs"


def main() -> None:
    cfg = yaml.safe_load((ROOT / "data/raw/p_lpcd/data.yaml").read_text())
    text: dict[str, dict[str, str]] = {"train": {}, "val": {}}
    for sp in text:
        for p in sorted((Path(cfg["path"]) / "labels" / sp).glob("*.txt")):
            rows = [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
            text[sp][p.stem] = decode([(cfg["names"][int(r[0])], *map(float, r[1:5])) for r in rows])[0]
    train = set(text["train"].values())
    seen = {k for k, t in text["val"].items() if t in train}
    new = set(text["val"]) - seen
    print(f"train: {len(text['train'])} images, {len(train)} distinct plates")
    print(f"val:   {len(text['val'])} images, {len(set(text['val'].values()))} distinct plates; "
          f"{len(seen)} images show a plate that is also in train, {len(new)} do not")
    for conf in ("0.4", "0.5"):
        for name in ("char_baseline_yolo11n", "synth_ft_yolo11n"):
            for sfx in ("", "_s1", "_s2"):
                d = RUNS / (name + sfx)
                f = d / f"plate_eval_v2_conf{conf}/errors.csv"
                f = f if f.exists() else d / f"plate_eval_conf{conf}/errors.csv"
                wrong = {Path(r["image"]).stem for r in csv.DictReader(open(f))}
                print(f"conf {conf} {name + sfx:26s} seen {len(seen - wrong)}/{len(seen)} = "
                      f"{1 - len(seen & wrong) / max(len(seen), 1):.1%}   unseen {len(new - wrong)}/{len(new)} = "
                      f"{1 - len(new & wrong) / max(len(new), 1):.1%}")


if __name__ == "__main__":
    main()
