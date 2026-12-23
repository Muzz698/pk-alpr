"""Re-split PR-LPCD so no plate number is in two splits (the published split leaks, see EVALUATION.md).

Images are grouped by plate number, and also by image similarity in case a label has a typo. Groups go
to train / val / test. Val is for early stopping only; results are reported on test.

    uv run python scripts/resplit_pr_lpcd.py
"""

from __future__ import annotations

import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from build_testset import dhash
from eval_plate_accuracy import decode

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/pr_lpcd_grouped"
TARGET = {"test": 150, "val": 80}  # the rest is train
SAME_PHOTO_BITS = 48


def main() -> None:
    cfg = yaml.safe_load((ROOT / "data/raw/p_lpcd/data.yaml").read_text())
    names39 = yaml.safe_load((ROOT / "configs/pr_lpcd_39cls.yaml").read_text())["names"]
    names39 = list(names39.values()) if isinstance(names39, dict) else names39
    assert [str(n) for n in names39[:37]] == [str(n) for n in cfg["names"]], "class ids differ"
    imgs = sorted((Path(cfg["path"]) / "images").glob("*/*"))
    assert len({p.stem for p in imgs}) == len(imgs), "duplicate file names"
    lbls = [Path(str(p).replace("/images/", "/labels/")).with_suffix(".txt") for p in imgs]
    text = []
    for q in lbls:
        rows = [ln.split() for ln in q.read_text().splitlines() if ln.strip()]
        text.append(decode([(cfg["names"][int(r[0])], *map(float, r[1:5])) for r in rows])[0])

    parent = list(range(len(imgs)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    first: dict[str, int] = {}
    for i, t in enumerate(text):
        parent[find(i)] = find(first.setdefault(t, i))
    h = np.stack([dhash(cv2.imread(str(p))) for p in imgs])
    for i in range(len(imgs)):
        for j in np.flatnonzero((h[i + 1:] != h[i]).sum(1) <= SAME_PHOTO_BITS) + i + 1:
            if find(i) != find(int(j)):
                print(f"merged by similarity: {imgs[i].name} {text[i]} / {imgs[j].name} {text[j]}")
                parent[find(int(j))] = find(i)
    groups = defaultdict(list)
    for i in range(len(imgs)):
        groups[find(i)].append(i)
    order = [groups[k] for k in sorted(groups)]
    random.Random(0).shuffle(order)
    split: dict[str, list[int]] = {"test": [], "val": [], "train": []}
    for g in order:
        s = next((s for s in ("test", "val") if len(split[s]) + len(g) <= TARGET[s]), "train")
        split[s] += g

    if OUT.exists():
        shutil.rmtree(OUT)  # only ever written by this script
    for s, idx in split.items():
        for d in ("images", "labels"):
            (OUT / d / s).mkdir(parents=True)
        for i in idx:
            shutil.copy(imgs[i], OUT / "images" / s / imgs[i].name)
            shutil.copy(lbls[i], OUT / "labels" / s / lbls[i].name)
        print(f"{s}: {len(idx)} images, {len({text[i] for i in idx})} plates")
    sets = {s: {text[i] for i in idx} for s, idx in split.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    (OUT / "data.yaml").write_text(yaml.dump({"path": str(OUT), "train": "images/train", "val": "images/val",
                                              "test": "images/test", "nc": 39, "names": [str(n) for n in names39]},
                                             sort_keys=False))


if __name__ == "__main__":
    main()
