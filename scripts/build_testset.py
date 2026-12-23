"""Build a held-out, cross-dataset plate-reading test set from detection-only datasets.

Steps (run in order):
    crop    cut plates out of data/raw/pk_*, drop tiny ones and duplicates (including anything
            that also appears in PR-LPCD, our training source), sample evenly across sources
    draft   pre-read every crop with one or more trained models
    review  local web page (127.0.0.1) where a person confirms or corrects every plate

    uv run python scripts/build_testset.py crop --n 400
    uv run python scripts/build_testset.py draft --weights A/best.pt B/best.pt
    uv run python scripts/build_testset.py review          # add --blind to hide the drafts

Only human-reviewed rows (labels.csv) are ground truth; unreviewed drafts must never be scored. `draft`
uses the models under test, which can bias a reviewer. For testset_v1 the drafts were read by an AI
assistant (Claude) instead; drafts.json then also holds province, fancy, "check" (unsure) and "skip"
(a repeat, or a plate number in PR-LPCD).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/testset_v1"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PROVINCES = {"Punjab", "Sindh", "Islamabad", "KP", "Balochistan", "Gilgit-Baltistan", "Unknown"}


def dhash(img: np.ndarray, n: int = 16) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def nearest(h: np.ndarray, pool: list[np.ndarray]) -> int:
    return int((np.stack(pool) != h).sum(1).min()) if pool else 10**6


def plate_boxes(label: Path, plate_ids: set[int]):
    """Yield normalised (x0, y0, x1, y1). Accepts YOLO boxes and polygons."""
    for line in label.read_text().splitlines():
        v = line.split()
        if len(v) < 5 or int(float(v[0])) not in plate_ids:
            continue
        c = list(map(float, v[1:]))
        if len(c) == 4:
            yield c[0] - c[2] / 2, c[1] - c[3] / 2, c[0] + c[2] / 2, c[1] + c[3] / 2
        else:
            yield min(c[0::2]), min(c[1::2]), max(c[0::2]), max(c[1::2])


def cmd_crop(a) -> None:
    raw, out = Path(a.raw), Path(a.out)
    if (out / "labels.csv").exists():
        raise SystemExit(f"{out} already has reviewed labels; use a new --out so they are not mixed up.")
    sources = sorted(d for d in raw.glob("pk_*") if (d / "data.yaml").exists())
    if not sources:
        raise SystemExit(f"No pk_* datasets in {raw}. Run scripts/download_data.py first.")
    ref = [dhash(cv2.imread(str(p))) for p in sorted((raw / "p_lpcd").rglob("images/*/*"))
           if p.suffix.lower() in EXTS]
    print(f"{len(ref)} PR-LPCD plates used for the overlap check")
    if not ref and not a.allow_no_ref:
        raise SystemExit("PR-LPCD not found, so training overlap cannot be checked.")

    kept: dict[str, list] = defaultdict(list)
    seen: list[np.ndarray] = []
    stats: dict[str, Counter] = defaultdict(Counter)
    for src in sources:
        names = yaml.safe_load((src / "data.yaml").read_text())["names"]
        names = dict(enumerate(names)) if isinstance(names, list) else names
        ids = {int(i) for i, n in names.items() if "plate" in str(n).lower()}
        st, bases = stats[src.name], set()
        for img_p in sorted(p for p in src.rglob("images/*") if p.suffix.lower() in EXTS):
            base = img_p.name.split(".rf.")[0]  # Roboflow exports several augmented copies per photo
            if base in bases:
                st["augmented_copy"] += 1
                continue
            bases.add(base)
            lbl = img_p.parent.parent / "labels" / (img_p.stem + ".txt")
            img = cv2.imread(str(img_p))
            if img is None or not lbl.exists():
                st["no_image_or_label"] += 1
                continue
            H, W = img.shape[:2]
            for k, (x0, y0, x1, y1) in enumerate(plate_boxes(lbl, ids)):
                x0, x1, y0, y1 = x0 * W, x1 * W, y0 * H, y1 * H
                if x1 - x0 < a.min_width:
                    st["too_small"] += 1
                    continue
                tight = img[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
                if tight.size == 0:
                    continue
                h = dhash(tight)
                if nearest(h, ref) <= a.dup_bits:
                    st["in_pr_lpcd"] += 1
                    continue
                if nearest(h, seen) <= a.dup_bits:
                    st["duplicate"] += 1
                    continue
                seen.append(h)
                mx, my = (x1 - x0) * a.margin, (y1 - y0) * a.margin
                crop = img[max(0, int(y0 - my)):int(y1 + my), max(0, int(x0 - mx)):int(x1 + mx)]
                kept[src.name].append((f"{src.name}__{len(kept[src.name]):05d}.png", crop,
                                       str(img_p.relative_to(raw)), k))
                st["usable"] += 1

    pool = {s: [x[0] for x in v] for s, v in kept.items()}
    used = {r["file"] for m in a.exclude for r in csv.DictReader(open(Path(m) / "manifest.csv"))}
    if used:  # crop names are stable for the same data and options, so earlier sets can be left out by name
        gone = used - {n for v in pool.values() for n in v}
        if gone:
            raise SystemExit(f"{len(gone)} crops of an earlier set were not found; use the same crop options.")
        kept = {s: [x for x in v if x[0] not in used] for s, v in kept.items()}
        kept = {s: v for s, v in kept.items() if v}
    # Even sampling: a small source contributes everything, the rest is shared by the larger ones.
    rng, quota, left = random.Random(a.seed), {}, a.n
    order = sorted(kept, key=lambda s: len(kept[s]))
    for i, s in enumerate(order):
        quota[s] = min(len(kept[s]), left // (len(order) - i))
        left -= quota[s]
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for s in sorted(kept):
        for name, crop, origin, k in rng.sample(kept[s], quota[s]):
            cv2.imwrite(str(out / "images" / name), crop)
            rows.append({"file": name, "source": s, "origin": origin, "box": k,
                         "width": crop.shape[1], "height": crop.shape[0]})
    if a.rest:
        taken, rest = {r["file"] for r in rows}, Path(a.rest)
        rest.mkdir(parents=True, exist_ok=True)
        for v in kept.values():
            for name, crop, _, _ in v:
                if name not in taken:
                    cv2.imwrite(str(rest / name), crop)
    rng.shuffle(rows)  # mix sources so review fatigue does not hit one source only
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "origin", "box", "width", "height"])
        w.writeheader(); w.writerows(rows)
    report = {"args": {k: v for k, v in vars(a).items() if k != "fn"}, "selected": len(rows),
              "quota": quota, "stats": {k: dict(v) for k, v in stats.items()}}
    (out / "crop_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def cmd_draft(a) -> None:
    from eval_plate_accuracy import decode
    from ultralytics import YOLO

    out = Path(a.out)
    files = [r["file"] for r in csv.DictReader(open(out / "manifest.csv"))]
    drafts: dict[str, list[str]] = {f: [] for f in files}
    for w in a.weights:
        model = YOLO(w)
        for f in files:
            r = model.predict(str(out / "images" / f), imgsz=512, conf=a.conf, device=a.device, verbose=False)[0]
            boxes = [(r.names[int(c)], *b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]
            drafts[f].append(decode(boxes)[0])
    (out / "drafts.json").write_text(json.dumps({"weights": a.weights, "drafts": drafts}, indent=1))
    agree = sum(len(set(v)) == 1 and v[0] != "" for v in drafts.values())
    print(f"{len(files)} drafts written; all models agree on {agree}")


PAGE = """<!doctype html><meta charset=utf-8><title>Plate review</title><style>
body{font:16px system-ui;max-width:760px;margin:24px auto;padding:0 16px;text-align:center;background:#fff;color:#111}
img{width:100%;height:340px;object-fit:contain;background:#eee}
input{font:32px ui-monospace,monospace;width:100%;box-sizing:border-box;text-align:center;text-transform:uppercase;margin:12px 0;padding:8px}
button,select{font:16px system-ui;padding:10px 16px;margin:4px}label{margin:0 10px}#chk{color:#8a4b00;font-weight:600;min-height:24px}p{color:#444}#msg{color:#b00020}</style>
<h2 id=pos></h2><img id=im alt="plate"><div id=chk></div><input id=t autocomplete=off spellcheck=false aria-label="Plate text">
<div><label>Province <select id=pv><option>Punjab<option>Sindh<option>Islamabad<option>KP<option>Balochistan<option>Gilgit-Baltistan<option>Unknown</select></label>
<label><input type=checkbox id=fz style="width:20px;height:20px;margin:0 6px;vertical-align:middle">Fancy lettering</label></div>
<div><button id=back>Back</button><button id=bad>Unreadable or cut off</button><button id=for>Not a Pakistani plate photo</button><button id=ok>Save (Enter)</button></div>
<p id=msg></p><p>Type only the registration: top row first, left to right, no spaces or dashes.
Leave out province names (PUNJAB, SINDH, ISLAMABAD) and Urdu. If you are not sure of every character, press Unreadable.<br>Fancy = decorative or handwritten letters instead of the standard font.</p>
<script>
let d,i=0;const $=x=>document.getElementById(x);
function show(){if(i>=d.length){$('pos').textContent='All '+d.length+' plates reviewed. You can close this page.';
$('im').hidden=$('t').hidden=true;return}
$('im').hidden=$('t').hidden=false;const r=d[i];$('pos').textContent=(i+1)+' / '+d.length;
$('im').src='/img/'+r.file;$('pv').value=r.province||'Unknown';$('fz').checked=!!r.fancy;
$('chk').textContent=r.status?'Saved as: '+(r.status==='ok'?r.text:r.status):r.suggest!=='ok'?'Suggested: '+(r.suggest==='unreadable'?'unreadable or cut off':'not a Pakistani plate photo'):r.check?'Look closely: the draft may be wrong':'';$('t').value=r.status==='ok'?r.text:(r.status?'':r.draft);$('msg').textContent='';$('t').focus()}
async function save(status){if(i>=d.length)return;const text=status==='ok'?$('t').value.toUpperCase().replace(/[^A-Z0-9]/g,''):'';
if(status==='ok'&&!text){$('msg').textContent='Type the plate, or press Unreadable.';return}
try{const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({file:d[i].file,text,status,province:$('pv').value,fancy:$('fz').checked})});if(!r.ok)throw 0}
catch(e){$('msg').textContent='Not saved. Is the review script still running?';return}
d[i].text=text;d[i].status=status;d[i].province=$('pv').value;d[i].fancy=$('fz').checked;i++;show()}
$('ok').onclick=()=>save('ok');$('bad').onclick=()=>save('unreadable');
$('for').onclick=()=>save('not_pakistani');
$('back').onclick=()=>{if(i>0){i--;show()}};
$('t').onkeydown=e=>{if(e.key==='Enter')save('ok')};
fetch('/data').then(r=>r.json()).then(x=>{d=x;i=d.findIndex(r=>!r.status);if(i<0)i=d.length;show()});
</script>"""


def cmd_review(a) -> None:
    out = Path(a.out)
    files = [r["file"] for r in csv.DictReader(open(out / "manifest.csv"))]
    dp, lp = out / "drafts.json", out / "labels.csv"
    saved = json.loads(dp.read_text()) if dp.exists() else {}
    drafts, meta = {} if a.blind else saved.get("drafts", {}), saved.get("meta", {})
    files = [f for f in files if not meta.get(f, {}).get("skip")]
    labels = {r["file"]: r for r in csv.DictReader(open(lp))} if lp.exists() else {}

    class H(BaseHTTPRequestHandler):
        def reply(self, body: bytes, ctype: str, code: int = 200) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            name = self.path.removeprefix("/img/")
            if self.path == "/":
                self.reply(PAGE.encode(), "text/html")
            elif self.path == "/data":
                rows = [{"file": f, "draft": (drafts.get(f) or [""])[-1],
                         "text": labels.get(f, {}).get("text", ""),
                         "province": labels.get(f, {}).get("province") or meta.get(f, {}).get("province", "Unknown"),
                         "fancy": labels[f]["fancy"] == "1" if f in labels else meta.get(f, {}).get("fancy", False),
                         "check": meta.get(f, {}).get("check", False),
                         "suggest": "ok" if a.blind else meta.get(f, {}).get("status", "ok"),
                         "status": labels.get(f, {}).get("status", "")} for f in files]
                self.reply(json.dumps(rows).encode(), "application/json")
            elif name in files:
                self.reply((out / "images" / name).read_bytes(), "image/png")
            else:
                self.reply(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            # JSON content type forces a CORS preflight, so other sites cannot write labels.
            if self.path != "/save" or self.headers.get("Content-Type") != "application/json":
                return self.reply(b"bad request", "text/plain", 400)
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ok = r["file"] in files and (r["status"] in ("unreadable", "not_pakistani")
                                         or (r["status"] == "ok" and re.fullmatch(r"[A-Z0-9]+", r["text"])))
            if not ok or r["province"] not in PROVINCES:
                return self.reply(b"bad label", "text/plain", 400)
            labels[r["file"]] = {"file": r["file"], "text": r["text"], "status": r["status"],
                                 "province": r["province"], "fancy": int(bool(r["fancy"])), "mode": "blind" if a.blind else "draft"}
            tmp = lp.with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["file", "text", "status", "province", "fancy", "mode"])
                w.writeheader(); w.writerows(labels.values())
            tmp.replace(lp)
            self.reply(b"{}", "application/json")

        def log_message(self, *_) -> None:
            pass

    print(f"Review {len(files)} plates ({len(labels)} done) at http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        HTTPServer(("127.0.0.1", a.port), H).serve_forever()
    except KeyboardInterrupt:
        print(f"\n{len(labels)} labels in {lp}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    c = sub.add_parser("crop"); c.set_defaults(fn=cmd_crop)
    c.add_argument("--raw", default=str(RAW)); c.add_argument("--n", type=int, default=400)
    c.add_argument("--min-width", type=int, default=60, help="skip plates narrower than this (px)")
    c.add_argument("--margin", type=float, default=0.05)
    c.add_argument("--dup-bits", type=int, default=48, help="of 256 hash bits; at or below = same plate (checked by eye on PR-LPCD)")
    c.add_argument("--allow-no-ref", action="store_true")
    c.add_argument("--exclude", nargs="*", default=[], help="earlier test sets whose crops must not be reused")
    c.add_argument("--rest", help="write the crops in no test set here (safe to look at when designing templates)")
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("draft"); d.set_defaults(fn=cmd_draft)
    d.add_argument("--weights", nargs="+", required=True)
    d.add_argument("--conf", type=float, default=0.4); d.add_argument("--device", default="mps")
    r = sub.add_parser("review"); r.set_defaults(fn=cmd_review)
    r.add_argument("--blind", action="store_true", help="do not show drafts (no anchoring, more typing)")
    r.add_argument("--port", type=int, default=8765)
    for p in (c, d, r):
        p.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
