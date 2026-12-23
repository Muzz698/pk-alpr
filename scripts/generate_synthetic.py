"""Generate a synthetic Pakistani plate dataset in YOLO format.

    uv run python scripts/generate_synthetic.py --n 2000 --out data/processed/synth_v1
    uv run python scripts/generate_synthetic.py --preview 24     # contact sheet with boxes drawn

Output: images/{train,val}, labels/{train,val}, meta.jsonl (text, Urdu, template, province), data.yaml.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image, ImageDraw  # noqa: E402

from pkalpr.data.synth import PlateRenderer  # noqa: E402


def preview(r: PlateRenderer, n: int, out: Path, clean: bool) -> None:
    tiles = []
    names = r.template_names
    for i in range(n):
        p = r.render_clean(names[i % len(names)])
        if not clean:
            p = r.augment(p)
        im = p.image.copy().resize((360, int(360 * p.image.height / p.image.width)))
        s = 360 / p.image.width
        d = ImageDraw.Draw(im)
        for b in p.boxes:
            col = (255, 0, 0) if b.cls in ("HEADER", "URDU", "PUNJAB") else (0, 200, 255)
            d.rectangle([b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s], outline=col, width=1)
        cap = Image.new("RGB", (360, 22), "white")
        ImageDraw.Draw(cap).text((4, 4), f"{p.template}: {p.text}", fill="black")
        tile = Image.new("RGB", (360, im.height + 22), "white")
        tile.paste(im, (0, 0)); tile.paste(cap, (0, im.height))
        tiles.append(tile)
    cols = 4
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * 365, ((len(tiles) + cols - 1) // cols) * (th + 5)), (90, 90, 90))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 365, (i // cols) * (th + 5)))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"preview -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/plate_templates.yaml"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default=str(ROOT / "data/processed/synth_v1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean-frac", type=float, default=0.05, help="share of plates left un-augmented")
    ap.add_argument("--only", help="render just this template, e.g. fancy")
    ap.add_argument("--preview", type=int, default=0, help="only write a contact sheet of N plates")
    ap.add_argument("--preview-clean", action="store_true")
    args = ap.parse_args()

    r = PlateRenderer(args.config, seed=args.seed)
    if args.preview:
        name = "preview_clean.jpg" if args.preview_clean else "preview_aug.jpg"
        preview(r, args.preview, ROOT / "experiments/synth" / name, args.preview_clean)
        return

    out = Path(args.out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    split_rng = random.Random(args.seed + 1)
    with open(out / "meta.jsonl", "w", encoding="utf-8") as meta:
        for i in range(args.n):
            p = r.render_clean(args.only)
            if r.rng.random() >= args.clean_frac:
                p = r.augment(p)
            split = "val" if split_rng.random() < args.val_frac else "train"
            stem = f"syn_{i:06d}"
            p.image.save(out / "images" / split / f"{stem}.jpg", quality=95)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(r.yolo_lines(p)) + "\n")
            meta.write(json.dumps({"file": f"{split}/{stem}.jpg", "text": p.text, "urdu": p.urdu,
                                   "template": p.template, "province": p.province, **p.meta},
                                  ensure_ascii=False) + "\n")
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{args.n}", flush=True)
    names = ", ".join(f'"{c}"' for c in r.classes)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnc: {len(r.classes)}\nnames: [{names}]\n")
    print(f"wrote {args.n} plates -> {out}")


if __name__ == "__main__":
    main()
