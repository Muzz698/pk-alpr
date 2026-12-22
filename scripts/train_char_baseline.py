"""Baseline: YOLO character detector on PR-LPCD (real Punjab plates).

Each character is one detection; reading the plate = sorting boxes into rows, left to right
(see scripts/eval_plate_accuracy.py).

    uv run python scripts/train_char_baseline.py                    # full run
    uv run python scripts/train_char_baseline.py --epochs 1 --name smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--data", default=str(ROOT / "data/raw/p_lpcd/data.yaml"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=512)   # plates are ~500 px wide
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="char_baseline_yolo11n")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "experiments/runs"),
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        patience=25,
        workers=4,
        # Characters must not be mirrored or rotated far: a flipped "E" or "7" is a different glyph.
        fliplr=0.0,
        flipud=0.0,
        degrees=5.0,
        shear=2.0,
        # Small dataset: keep mosaic, turn it off for the last epochs so the model sees whole plates.
        mosaic=1.0,
        close_mosaic=15,
        plots=True,
    )
    metrics = model.val(data=args.data, imgsz=args.imgsz, device=args.device, split="val",
                        project=str(ROOT / "experiments/runs"), name=args.name + "_val", exist_ok=True)
    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
