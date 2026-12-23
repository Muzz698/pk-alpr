"""Mixed training list: every real PR-LPCD train plate plus an equal number of synthetic plates,
half fancy and half spread evenly over the standard templates. Images are listed, not copied.
Also writes the control list (real_x2): every real plate twice, so an epoch has the same number of
steps but no synthetic plates. Early stopping still uses the real val split only, as for the other models.

    uv run python scripts/make_mixed_set.py
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data/processed/pr_lpcd_grouped"
ap = argparse.ArgumentParser()
ap.add_argument("--syn", default="synth_v2", help="synthetic set to mix in")
ap.add_argument("--out", default="mixed_v1")
a = ap.parse_args()
SYN = ROOT / "data/processed" / a.syn

real = sorted((REAL / "images/train").glob("*.jpg"))
pools = defaultdict(list)
for line in (SYN / "meta.jsonl").read_text().splitlines():
    m = json.loads(line)
    if m["file"].startswith("train/"):
        pools["fancy" if m["fancy"] else m["template"]].append(SYN / "images" / m["file"])
rng = random.Random(0)
for v in pools.values():
    rng.shuffle(v)
n_fancy = len(real) // 2
syn = pools.pop("fancy")[:n_fancy]
assert len(syn) == n_fancy
names = sorted(pools)
counts = {t: 0 for t in names}
for i in range(len(real) - n_fancy):
    t = names[i % len(names)]
    syn.append(pools[t].pop())
    counts[t] += 1
files = real + syn
for f in files:
    assert f.exists() and Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt").exists(), f

cfg = yaml.safe_load((REAL / "data.yaml").read_text())
assert cfg["names"] == yaml.safe_load((SYN / "data.yaml").read_text())["names"]
for name, train in ((a.out, files), ("real_x2", real * 2)):
    out = ROOT / "data/processed" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n".join(map(str, train)) + "\n")
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out), "train": "train.txt", "val": str(REAL / "images/val"), "test": str(REAL / "images/test"),
        "nc": len(cfg["names"]), "names": cfg["names"]}, sort_keys=False))
print(f"real {len(real)} + synthetic {len(syn)} (fancy {n_fancy}, {counts})")
