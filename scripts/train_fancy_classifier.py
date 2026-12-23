"""Standard vs fancy (non-standard) plate classifier, trained on synthetic plates only.

Two checks: recall on synthetic fancy plates drawn with fonts never used in training, and the false
alarm rate on real PR-LPCD plates, assumed standard. Recall on REAL fancy plates is not measured here.

    uv run python scripts/train_fancy_classifier.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from pkalpr.data.synth import PlateRenderer, ensure_raqm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/fancy_cls"
HELD_OUT_FONTS = {"Chalkduster", "Times New Roman Bold Italic", "SignPainter", "Trattatello", "Phosphate"}


def square(img: np.ndarray, n: int = 224) -> np.ndarray:
    """Letterbox, so the classifier's centre crop never cuts off the plate ends."""
    s = n / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.full((n, n, 3), 114, np.uint8)
    y, x = (n - img.shape[0]) // 2, (n - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img[:n, :n]
    return out


def make_data(n: int) -> None:
    if DATA.exists():
        shutil.rmtree(DATA)  # only ever written by this script
    for split, count, seed in (("train", n, 11), ("val", n // 8, 12), ("test", n // 5, 13)):
        r = PlateRenderer(ROOT / "configs/plate_templates.yaml", seed=seed)
        fancy = r.cfg["templates"]["fancy"]
        fancy["fonts"] = [f for f in fancy["fonts"] if (f in HELD_OUT_FONTS) == (split == "test")]
        standard = [t for t in r.template_names if t != "fancy"]
        for cls in ("fancy", "standard"):
            d = DATA / split / cls
            d.mkdir(parents=True)
            for i in range(count):
                p = r.render_clean("fancy" if cls == "fancy" else standard[i % len(standard)])
                if r.rng.random() > 0.05:
                    p = r.augment(p)
                cv2.imwrite(str(d / f"{i:05d}.jpg"), square(np.asarray(p.image)[:, :, ::-1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2500, help="training plates per class")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="fancy_cls_yolo11n")
    a = ap.parse_args()
    ensure_raqm()
    from ultralytics import YOLO

    make_data(a.n)
    # Backbone from the detector weights we already have, so nothing is downloaded.
    model = YOLO("yolo11n-cls.yaml").load(str(ROOT / "weights/yolo11n.pt"))
    model.train(data=str(DATA), epochs=a.epochs, imgsz=224, batch=64, device=a.device, seed=0, workers=4,
                project=str(ROOT / "experiments/runs"), name=a.name, exist_ok=True, patience=8,
                fliplr=0.0, auto_augment=None, erasing=0.2, scale=0.2, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3)
    run = ROOT / "experiments/runs" / a.name
    model = YOLO(run / "weights/best.pt")

    def flagged(paths: list[Path], letterbox: bool) -> list[str]:
        out = []
        for p in paths:
            im = cv2.imread(str(p))
            r = model.predict(square(im) if letterbox else im, imgsz=224, device=a.device, verbose=False)[0]
            if r.names[r.probs.top1] == "fancy":
                out.append(p.name)
        return out

    res = {}
    for key, folder, lb in (("synthetic_fancy_unseen_fonts", DATA / "test/fancy", False),
                            ("synthetic_standard", DATA / "test/standard", False),
                            ("real_pr_lpcd_standard", ROOT / "data/processed/pr_lpcd_grouped/images", True)):
        paths = sorted(p for p in folder.rglob("*") if p.is_file())
        f = flagged(paths, lb)
        res[key] = {"plates": len(paths), "flagged_fancy": len(f), "rate": round(len(f) / len(paths), 4),
                    "examples": f[:20]}
    (run / "fancy_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
