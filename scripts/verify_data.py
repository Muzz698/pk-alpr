"""Check every downloaded dataset in data/raw/: image/label counts, empty or broken labels,
images without labels, and boxes outside [0, 1]. Writes a summary to data/raw/REPORT.md.

    uv run python scripts/verify_data.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check(ds: Path) -> dict:
    stats = {"images": 0, "labels": 0, "boxes": 0, "no_label": 0, "empty_label": 0,
             "bad_box": 0, "broken_img": 0, "splits": {}}
    for img in ds.rglob("*"):
        # only files under an images/ folder; supports both train/images/x.jpg and images/train/x.jpg
        if img.suffix.lower() not in IMG_EXT or "images" not in img.parts:
            continue
        stats["images"] += 1
        split = img.parent.parent.name if img.parent.name == "images" else img.parent.name
        stats["splits"][split] = stats["splits"].get(split, 0) + 1
        try:
            with Image.open(img) as im:
                im.verify()
        except Exception:
            stats["broken_img"] += 1
        parts = list(img.parts)
        i = len(parts) - 1 - parts[::-1].index("images")
        parts[i] = "labels"
        lbl = Path(*parts).with_suffix(".txt")
        if not lbl.exists():
            stats["no_label"] += 1
            continue
        stats["labels"] += 1
        lines = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        if not lines:
            stats["empty_label"] += 1
        for parts in lines:
            stats["boxes"] += 1
            try:
                coords = [float(x) for x in parts[1:5]]
                if len(parts) < 5 or any(c < 0 or c > 1 for c in coords):
                    stats["bad_box"] += 1
            except ValueError:
                stats["bad_box"] += 1
    return stats


def main() -> None:
    dsets = sorted(p for p in RAW.iterdir() if p.is_dir())
    if not dsets:
        print("No datasets in data/raw/. Run scripts/download_data.py first.")
        return
    rows = ["| dataset | images | splits | boxes | no label | empty | bad box | broken img |",
            "|---|---|---|---|---|---|---|---|"]
    total = 0
    for ds in dsets:
        s = check(ds)
        total += s["images"]
        splits = ", ".join(f"{k}:{v}" for k, v in sorted(s["splits"].items()))
        rows.append(f"| {ds.name} | {s['images']} | {splits} | {s['boxes']} | {s['no_label']} | "
                    f"{s['empty_label']} | {s['bad_box']} | {s['broken_img']} |")
    rows.append(f"\n**Total images: {total}**")
    report = "\n".join(rows)
    (RAW / "REPORT.md").write_text("# Raw data check\n\n" + report + "\n")
    print(report)


if __name__ == "__main__":
    main()
