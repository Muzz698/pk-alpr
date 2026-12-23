"""Compare the leak-free models: mean ± sd over seeds, paired McNemar per seed, a bootstrap over
plate numbers, and reading accuracy per synthetic template. Needs exp_grouped.sh and exp_mixed.sh.

    uv run python scripts/compare_grouped.py
"""

import csv
import json
import random
import statistics as st
import sys
from collections import defaultdict
from functools import lru_cache
from math import comb
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_plate_accuracy import decode  # noqa: E402

RUNS = ROOT / "experiments/runs"
MODELS = ("base", "base2", "synth", "ctrl", "mix")  # base2 and ctrl: real plates listed twice


def summary(run, d):
    return json.loads((RUNS / run / d / "summary.json").read_text())


@lru_cache(maxsize=None)
def errors(run, d):
    with open(RUNS / run / d / "errors.csv") as f:
        return {r["image"] for r in csv.DictReader(f)}


def fmt(v):
    return f"{[round(x, 1) for x in v]} {st.mean(v):.1f} ± {st.stdev(v):.1f}"


for d in ("test_conf0.4", "test_conf0.5", "fancy_conf0.5", "synthval_conf0.5"):
    p = summary("g_pretrain", d)
    print(f"## {d}  synthetic-only: acc {100 * p['plate_accuracy']:.1f} cer {100 * p['cer']:.1f}")
    for m in MODELS:
        S = [summary(f"g_{m}_s{i}", d) for i in range(3)]
        print(f"  {m:5} acc {fmt([100 * x['plate_accuracy'] for x in S])} | cer {fmt([100 * x['cer'] for x in S])}")

cfg = yaml.safe_load((ROOT / "data/processed/pr_lpcd_grouped/data.yaml").read_text())
gt = {}
for img in (Path(cfg["path"]) / cfg["test"]).glob("*.jpg"):
    rows = [ln.split() for ln in Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt").read_text().splitlines()]
    gt[img.name] = decode([(cfg["names"][int(q[0])], *map(float, q[1:5])) for q in rows if q])[0]
for d in ("test_conf0.4", "test_conf0.5"):
    for a, b in (("base", "synth"), ("base", "mix"), ("synth", "mix"), ("synth", "ctrl"), ("base", "ctrl"), ("ctrl", "mix"),
                 ("base", "base2"), ("base2", "ctrl"), ("base2", "mix")):
        A = [errors(f"g_{a}_s{i}", d) for i in range(3)]
        B = [errors(f"g_{b}_s{i}", d) for i in range(3)]
        out = []
        for x, y in zip(A, B):
            f, k = len(x - y), len(y - x)
            pv = min(1, 2 * sum(comb(f + k, j) for j in range(min(f, k) + 1)) / 2 ** (f + k))
            out.append(f"{f}/{k} p={pv:.2f}")
        g = defaultdict(list)
        for im, t in gt.items():
            g[t].append(sum((im in x) - (im in y) for x, y in zip(A, B)) / 3)
        G, rng = list(g.values()), random.Random(0)
        boot = []
        for _ in range(10000):
            c = [v for q in rng.choices(G, k=len(G)) for v in q]
            boot.append(100 * sum(c) / len(c))
        boot.sort()
        print(f"{d} {a}->{b}: {100 * sum(map(sum, G)) / len(gt):+.1f} CI [{boot[250]:.1f}, {boot[9750]:.1f}] fixes/breaks {out}")

tpl = defaultdict(list)
for ln in (ROOT / "data/processed/synth_v2/meta.jsonl").read_text().splitlines():
    r = json.loads(ln)
    if r["file"].startswith("val/"):
        tpl[r["template"]].append(Path(r["file"]).name)
d = "synthval_conf0.5"
print(f"## {d} per template, % correct: synthetic-only, " + ", ".join(MODELS))
for t, ims in sorted(tpl.items()) + [("ALL NON-FANCY", [i for t, v in tpl.items() if t != "fancy" for i in v])]:
    row = [100 * sum(i not in errors("g_pretrain", d) for i in ims) / len(ims)]
    for m in MODELS:
        E = [errors(f"g_{m}_s{s}", d) for s in range(3)]
        row.append(100 * sum(i not in e for e in E for i in ims) / len(ims) / 3)
    print(f"  {t:18} n={len(ims):3} " + " ".join(f"{x:6.1f}" for x in row))
