"""Download the public Pakistani plate datasets listed in configs/datasets.yaml.

Each source goes to data/raw/<name>/ in YOLOv8 format, kept separate so we can run
leave-one-dataset-out evaluation later.

Needs a free Roboflow API key (https://app.roboflow.com/settings/api), either as the
ROBOFLOW_API_KEY environment variable or in the git-ignored .env file:
    ROBOFLOW_API_KEY=...
    uv run python scripts/download_data.py            # all sources
    uv run python scripts/download_data.py --only pk_joe   # one source (good smoke test)
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MIN_FREE_GB = 5


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="dataset names to download")
    ap.add_argument("--format", default="yolov8")
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        print("ROBOFLOW_API_KEY is not set. Create a free key at https://app.roboflow.com/settings/api and put it in .env")
        return 1

    if free_gb(RAW) < MIN_FREE_GB:
        print(f"Only {free_gb(RAW):.1f} GB free; need at least {MIN_FREE_GB} GB. Free some space first.")
        return 1

    from roboflow import Roboflow  # imported late so --help works without it

    cfg = yaml.safe_load((ROOT / "configs" / "datasets.yaml").read_text())
    rf = Roboflow(api_key=key)

    failed = []
    for ds in cfg["roboflow"]:
        if args.only and ds["name"] not in args.only:
            continue
        dest = RAW / ds["name"]
        if dest.exists() and any(dest.iterdir()):
            print(f"[skip] {ds['name']} already in {dest}")
            continue
        try:
            project = rf.workspace(ds["workspace"]).project(ds["project"])
            versions = project.versions()
            if not versions:
                raise RuntimeError("project has no exported versions")
            latest = max(versions, key=lambda v: int(str(v.version).split("/")[-1]))
            print(f"[get ] {ds['name']} v{latest.version} -> {dest}")
            latest.download(args.format, location=str(dest), overwrite=True)
        except Exception as e:  # keep going; report at the end
            print(f"[fail] {ds['name']}: {e}")
            failed.append(ds["name"])

    print(f"\nDone. Free disk: {free_gb(RAW):.1f} GB")
    if failed:
        print("Failed:", ", ".join(failed))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
