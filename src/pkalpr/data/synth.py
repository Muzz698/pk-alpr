"""Synthetic Pakistani license plates with exact per-character boxes.

Templates live in configs/plate_templates.yaml. Each plate is rendered character by character,
so every box is the ink bounding box of that glyph. Geometric augmentations are applied through a
single homography that also maps the boxes, so labels stay exact after warping.

Urdu text needs Pillow's RAQM layout (libraqm + fribidi). On macOS: `brew install fribidi`;
`ensure_raqm()` re-launches the process with the Homebrew library path if needed.
"""

from __future__ import annotations

import io
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
RENDER_W = 640  # plate width in pixels before augmentation


FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/System/Library/Fonts")]
FANCY_COLOURS = [(20, 20, 22), (248, 248, 246), (190, 25, 30), (20, 60, 150), (15, 100, 55), (245, 205, 40),
                 (212, 175, 85), (190, 192, 196), (235, 110, 160), (110, 40, 130), (240, 130, 30), (60, 190, 210)]


def ensure_raqm() -> None:
    """Pillow loads fribidi at process start, so set the library path and re-exec once."""
    if features.check("raqm"):
        return
    if os.environ.get("_PKALPR_REEXEC"):
        sys.exit("Urdu shaping unavailable: install fribidi (`brew install fribidi`).")
    env = dict(os.environ, DYLD_FALLBACK_LIBRARY_PATH="/opt/homebrew/lib:/usr/local/lib",
               _PKALPR_REEXEC="1")
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


@dataclass
class Box:
    cls: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class Plate:
    image: Image.Image
    boxes: list[Box]
    text: str              # Latin reading, rows top→bottom, left→right (header words excluded)
    urdu: str
    template: str
    province: str
    meta: dict = field(default_factory=dict)


class FontCache:
    def __init__(self) -> None:
        self._c: dict = {}

    def get(self, path: str, size: int, urdu: bool = False) -> ImageFont.FreeTypeFont:
        key = (path, size, urdu)
        if key not in self._c:
            kw = {"layout_engine": ImageFont.Layout.RAQM} if urdu else {}
            self._c[key] = ImageFont.truetype(path, size, **kw)
        return self._c[key]


def ink_bbox(font, text: str, urdu: bool = False) -> tuple[int, int, int, int]:
    """Ink bbox of text drawn at origin (0,0) with anchor 'ls' (left-baseline)."""
    kw = {"direction": "rtl", "language": "ur"} if urdu else {}
    return ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font, anchor="ls", **kw)


def fit_size(fonts: FontCache, path: str, target_h: float, sample: str, urdu: bool = False) -> int:
    ref = 100
    x0, y0, x1, y1 = ink_bbox(fonts.get(path, ref, urdu), sample, urdu)
    return max(6, int(ref * target_h / max(1, (y1 - y0))))


def sample_fmt(fmt: str, rng: random.Random) -> str:
    choice = rng.choice(fmt.split("|"))
    return "".join(rng.choice(LETTERS) if c == "L" else rng.choice(DIGITS) if c == "D" else c
                   for c in choice)


class PlateRenderer:
    def __init__(self, cfg_path: str | Path, seed: int = 0) -> None:
        ensure_raqm()
        self.cfg = yaml.safe_load(Path(cfg_path).read_text())
        self.classes: list[str] = self.cfg["classes"]
        self.cls_id = {c: i for i, c in enumerate(self.classes)}
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.fonts = FontCache()
        self.latin_fonts = [f for f in self.cfg["fonts"]["latin"] if Path(f).exists()]
        self.urdu_fonts = [f for f in self.cfg["fonts"]["urdu"] if Path(f).exists()]
        if not self.latin_fonts or not self.urdu_fonts:
            raise FileNotFoundError("No usable fonts found; edit fonts: in plate_templates.yaml")
        names = list(self.cfg["templates"])
        self.template_names = names
        self.template_weights = [self.cfg["templates"][n].get("weight", 1.0) for n in names]

    # ------------------------------------------------------------------ drawing
    def _draw_word(self, draw, mask_layer, text, font, x, baseline, fill, urdu=False):
        kw = {"direction": "rtl", "language": "ur"} if urdu else {}
        draw.text((x, baseline), text, font=font, fill=fill, anchor="ls", **kw)
        m = Image.new("L", mask_layer.size, 0)
        ImageDraw.Draw(m).text((x, baseline), text, font=font, fill=255, anchor="ls", **kw)
        return m.getbbox()

    def _draw_row(self, draw, canvas, row, W, H, latin_font, color, boxes, tracking):
        y0, y1 = row["y"][0] * H, row["y"][1] * H
        band = y1 - y0
        x = row["x0"] * W
        max_x = W * row.get("x1", 0.96)
        texts = []
        # Pre-sample all parts, then shrink the font until the row fits.
        parts, linked = [], False
        for p in row["parts"]:
            if self.rng.random() >= p.get("p", 1.0):
                continue
            s = sample_fmt(p["link_fmt"] if linked and "link_fmt" in p else p["fmt"], self.rng)
            linked = linked or (p.get("link", False) and len(s) < 3)  # short series carry four digits
            if s:
                parts.append((s, {**p, "sep": self.rng.choice(p["sep"])} if "sep" in p else p))
        scale = 1.0
        for _ in range(20):
            width = 0.0
            for s, p in parts:
                size = fit_size(self.fonts, latin_font, band * (0.45 if p.get("small") else 0.92) * scale, "A0")
                f = self.fonts.get(latin_font, size)
                width += (p.get("gap", 0.02) * W if p is not parts[0][1] else 0) + sum(f.getlength(c) + tracking * size for c in s)
            if x + width <= max_x:
                break
            scale *= 0.92
        if row.get("align") == "center":
            x += max(0.0, (max_x - x - width) / 2)
        for s, p in parts:
            small = p.get("small", False)
            size = fit_size(self.fonts, latin_font, band * (0.45 if small else 0.92) * scale, "A0")
            f = self.fonts.get(latin_font, size)
            gap = p.get("gap", 0.02) * W if texts else 0
            if texts and p.get("sep") == "dash":  # separators are not characters, so they get no box
                hw, r = min(gap * 0.28, band * 0.14), band * 0.035 * scale
                cx, cy = x + gap / 2, y1 - band * (0.04 + 0.46 * scale)
                draw.rectangle([cx - hw, cy - r, cx + hw, cy + r], fill=color)
            if texts and (p.get("dot") or p.get("sep") == "dot"):
                r = band * 0.045 * scale
                cx, cy = x + gap / 2, y1 - band * (0.04 + 0.46)
                draw.rounded_rectangle([cx - r, cy - r, cx + r, cy + r], radius=r * 0.4, fill=color)
            if texts and p.get("emblem"):
                self._draw_emblem(draw, x + gap / 2, y1 - band * 0.45, min(gap * 0.36, band * 0.3), p["emblem"])
            x += gap
            # Full-size glyphs are centred in the band; small glyphs (year / suffix) align with the
            # top or bottom of the full-size text, as on real plates.
            main_baseline = y1 - band * 0.04 - band * (1 - scale) * 0.46
            if small and p.get("align") == "top":
                baseline = main_baseline - band * 0.92 * scale + band * 0.45 * scale
            else:
                baseline = main_baseline
            for ch in s:
                bb = self._draw_word(draw, canvas, ch, f, x, baseline, color)
                if bb:
                    boxes.append(Box(ch, *bb))
                x += f.getlength(ch) + tracking * size
            texts.append(s)
        return "".join(texts)

    def _draw_header(self, draw, canvas, header, W, H, province, color, boxes):
        y0, y1 = header["y"][0] * H, header["y"][1] * H
        band = y1 - y0
        urdu_txt = header.get("urdu") or (self.cfg["province_urdu"].get(province) if header.get("urdu_from") else None)
        if header.get("urdu_from") and province == "Any":
            urdu_txt = self.rng.choice(list(self.cfg["province_urdu"].values()))
        latin = header.get("latin")
        if isinstance(latin, list):
            latin = self.rng.choice(latin)
        if latin:
            lf = self.rng.choice(self.latin_fonts)
            size = fit_size(self.fonts, lf, band * 0.7, "A")
            f = self.fonts.get(lf, size)
            hx0, hx1 = (v * W for v in header.get("x", (0.1, 0.9)))  # used by Latin-only headers
            while f.getlength(latin) > (W * 0.5 if urdu_txt else hx1 - hx0) and size > 6:
                size -= 1
                f = self.fonts.get(lf, size)
            x = (W * 0.06) if urdu_txt else (hx0 + hx1 - f.getlength(latin)) / 2
            bb = self._draw_word(draw, canvas, latin, f, x, y1 - band * 0.12, color)
            if bb:
                boxes.append(Box(header.get("latin_class", "HEADER"), *bb))
        if urdu_txt:
            uf = self.rng.choice(self.urdu_fonts)
            size = fit_size(self.fonts, uf, band * 0.95, urdu_txt, urdu=True)
            f = self.fonts.get(uf, size, urdu=True)
            bb0 = ink_bbox(f, urdu_txt, urdu=True)
            w = bb0[2] - bb0[0]
            limit = W * (0.4 if latin else 0.8)
            if w > limit:
                size = max(6, int(size * limit / w))
                f = self.fonts.get(uf, size, urdu=True)
                bb0 = ink_bbox(f, urdu_txt, urdu=True)
                w = bb0[2] - bb0[0]
            x = (W * 0.94 - w - bb0[0]) if latin else (W - w) / 2 - bb0[0]
            baseline = y1 - band * 0.05 - (bb0[3])  # keep descenders inside the band
            bb = self._draw_word(draw, canvas, urdu_txt, f, x, baseline, color, urdu=True)
            if bb:
                boxes.append(Box("URDU", *bb))
        return urdu_txt or ""

    def _template_fonts(self, t) -> list[str]:
        if "fonts" not in t:
            return self.latin_fonts
        found = [str(f) for n in t["fonts"] for d in FONT_DIRS for e in (".ttf", ".ttc") if (f := d / (n + e)).exists()]
        return found or self.latin_fonts

    def _fancy_template(self, t) -> dict:
        """One random non-standard design. Text and background always differ enough to be readable."""
        rng = self.rng
        lum = lambda c: 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
        u = rng.random()
        if u < 0.5:
            bg, fg = (22, 22, 25), rng.choice([(244, 244, 242), (200, 202, 206)])
        elif u < 0.8:
            bg, fg = (243, 243, 240), (18, 18, 20)
        while u >= 0.8:
            bg, fg = rng.sample(FANCY_COLOURS, 2)
            if abs(lum(bg) - lum(fg)) > 95:
                break
        two = rng.random() < 0.4
        word = rng.random() < 0.6
        letters, digits = "LL|LLL|LLL", "D|DD|DDD|DDD|DDDD"
        sep = {"gap": rng.uniform(0.04, 0.12), "sep": ["none", "none", "dot", "dash"]}
        if two:
            y = [[0.05, 0.40], [0.42, 0.77]] if word else [[0.06, 0.49], [0.51, 0.94]]
            rows = [[{"fmt": letters}], [{"fmt": digits}]]
        else:
            y = [[0.12, 0.70]] if word else [[0.18, 0.84]]
            rows = [[{"fmt": letters}, {"fmt": digits, **sep}]]
        out = {"province": t["province"], "size": [rng.uniform(1.5, 2.2) if two else rng.uniform(2.0, 4.2), 1.0],
               "bg": bg, "text": fg, "border": rng.choice([fg, bg, rng.choice(FANCY_COLOURS)]), "fonts": t["fonts"],
               "rows": [{"y": yy, "x0": 0.05, "x1": 0.95, "align": "center", "parts": q} for yy, q in zip(y, rows)]}
        if word:
            out["header"] = {"latin": t["places"] if rng.random() < 0.7 else t["words"], "y": [0.78, 0.97]}
        out["bolts"] = t.get("bolts", 0)
        return out

    def _apply_variant(self, t) -> dict:
        """Merge one weighted entry of `variants` into the template."""
        if "variants" not in t:
            return t
        v = self.rng.choices(t["variants"], [x.get("w", 1) for x in t["variants"]])[0]
        t = {**t, **{k: x for k, x in v.items() if k not in ("w", "strip_color")}}
        if "strip_color" in v:
            t["strip"] = {**t["strip"], "color": v["strip_color"]}
        return t

    def _draw_bolts(self, d, W, H, fg):
        """Two screws near the top corners. Unlabelled on purpose: the model must learn to ignore them."""
        rng = self.rng
        r = H * rng.uniform(0.02, 0.04)
        x, y = W * rng.uniform(0.10, 0.2), H * rng.uniform(0.07, 0.12)
        col = rng.choice([(60, 60, 62), (150, 150, 152), (110, 90, 70)])
        for cx in (x, W - x):
            cy = y + H * rng.uniform(-0.01, 0.01)
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(35, 35, 35))

    def _draw_ajrak(self, d, x0, y0, x1, y1):
        """Repeating diamond pattern standing in for the Ajrak print (Sindh)."""
        red, cream, navy = (150, 45, 45), (235, 228, 205), (30, 35, 60)
        d.rectangle([x0, y0, x1, y1], fill=red)
        h, n = y1 - y0, self.rng.randint(4, 6)
        step, cy = (x1 - x0) / n, (y0 + y1) / 2
        for i in range(n):
            cx = x0 + (i + 0.5) * step
            for k, col in ((0.46, cream), (0.38, navy), (0.27, cream), (0.17, red)):
                q = k * h
                d.polygon([(cx - q, cy), (cx, cy - q), (cx + q, cy), (cx, cy + q)], fill=col)
            if i:
                ex, q = x0 + i * step, 0.13 * h
                d.rectangle([ex - q, cy - q, ex + q, cy + q], fill=navy, outline=cream, width=2)
                for ey in (y0 + 0.16 * h, y1 - 0.16 * h):
                    d.ellipse([ex - q, ey - q, ex + q, ey + q], outline=cream, width=2)

    def _draw_emblem(self, d, cx, cy, r, kind):
        """Small province emblem, simplified."""
        green = (45, 120, 75)
        if kind == "green_square":
            d.rectangle([cx - r, cy - r * 0.85, cx + r, cy + r * 0.85], outline=(30, 30, 30), width=2)
            d.pieslice([cx - r * 0.7, cy - r * 0.6, cx + r * 0.7, cy + r * 1.8], 180, 360, fill=green)
        else:
            d.ellipse([cx - r * 0.6, cy - r * 0.8, cx + r * 0.6, cy + r * 0.4], fill=green)
            d.arc([cx - r, cy - r, cx + r, cy + r], 20, 160, fill=green, width=max(2, int(r * 0.25)))

    def _draw_markhor(self, d, x0, x1, H):
        """Simplified markhor head with spiral horns (Gilgit-Baltistan strip)."""
        w, white = x1 - x0, (238, 240, 242)
        px = lambda u: x0 + u * w
        d.polygon([(px(0.36), 0.40 * H), (px(0.64), 0.40 * H), (px(0.54), 0.64 * H), (px(0.46), 0.64 * H)], fill=white)
        for m in (-1, 1):
            pts = [(px(0.5 + m * u), v * H) for u, v in ((0.08, 0.40), (0.20, 0.33), (0.13, 0.27), (0.27, 0.20), (0.22, 0.12))]
            d.line(pts, fill=white, width=max(3, int(0.05 * w)), joint="curve")
            d.polygon([(px(0.5 + m * 0.14), 0.42 * H), (px(0.5 + m * 0.33), 0.45 * H), (px(0.5 + m * 0.13), 0.48 * H)], fill=white)

    def _draw_mosque(self, d, x0, x1, H):
        """Simplified national emblem above the Faisal Mosque (Islamabad strip)."""
        w, white, green, dark = x1 - x0, (240, 242, 245), (30, 130, 70), (25, 25, 30)
        px = lambda u: x0 + u * w
        cx, cy, r = px(0.5), 0.24 * H, 0.10 * H
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=white, width=max(2, int(H * 0.018)))
        q = r * 0.5
        d.rectangle([cx - q, cy - q, cx + q, cy + q], fill=white)
        d.rectangle([cx - q, cy - q, cx, cy], fill=green)
        d.rectangle([cx, cy, cx + q, cy + q], fill=green)
        d.arc([cx - q * 0.5, cy - r * 1.5, cx + q * 0.5, cy - r * 1.05], 300, 200, fill=white, width=2)
        base = 0.79 * H
        for u, top in ((0.10, 0.45), (0.27, 0.36), (0.60, 0.48), (0.85, 0.43)):  # minarets
            m = 0.028 * w
            d.rectangle([px(u) - m, (top + 0.07) * H, px(u) + m, base], fill=white, outline=dark)
            d.polygon([(px(u) - m, (top + 0.07) * H), (px(u) + m, (top + 0.07) * H), (px(u), top * H)], fill=white)
        d.polygon([(px(0.16), base), (px(0.45), 0.57 * H), (px(0.80), base)], fill=white, outline=dark)
        d.polygon([(px(0.28), base), (px(0.52), 0.62 * H), (px(0.42), base)], fill=dark)
        d.rectangle([px(0.05), base, px(0.93), base + 0.025 * H], fill=white, outline=dark)

    def render_clean(self, name: str | None = None) -> Plate:
        rng = self.rng
        name = name or rng.choices(self.template_names, self.template_weights)[0]
        t = self.cfg["templates"][name]
        fancy = t.get("random_style", False)
        t = self._fancy_template(t) if fancy else self._apply_variant(t)
        W = RENDER_W
        H = int(W / (t["size"][0] / t["size"][1]))
        jitter = lambda c, a=12: tuple(int(np.clip(v + rng.randint(-a, a), 0, 255)) for v in c)
        bg, fg = jitter(t["bg"]), jitter(t["text"], 10)
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        boxes: list[Box] = []
        inset = 2 + int(t.get("border_inset", 0) * W)
        border_w = max(2, int(H * rng.uniform(0.015, 0.035)))
        d.rounded_rectangle([inset, inset, W - 1 - inset, H - 1 - inset], radius=int(H * 0.08),
                            outline=jitter(t["border"]), width=border_w)
        if "top_band" in t:
            a, b, y = inset + border_w, W - 1 - inset - border_w, t["top_band"]["height"] * H
            if "color" in t["top_band"]:
                d.rectangle([a, a, b, y], fill=jitter(t["top_band"]["color"]))
            else:
                self._draw_ajrak(d, a, a, b, y)
        if "emblem" in t:
            e = t["emblem"]
            self._draw_emblem(d, e["x"] * W, e["y"] * H, e["r"] * H, e["kind"])
        if rng.random() < t.get("bolts", 0):
            self._draw_bolts(d, W, H, fg)
        if rng.random() < t.get("sticker", 0):  # registration year, far smaller than the characters
            f = self.fonts.get(self.latin_fonts[0], max(8, int(H * 0.09)))
            d.text((W * 0.84, H * 0.17), f"20{rng.randint(8, 19):02d}", font=f, fill=fg, anchor="ls")
        if t.get("strip"):
            s = t["strip"]
            sw = int(s["width"] * W)
            x0 = 0
            if s.get("art"):
                x0 = inset + border_w
                d.rectangle([x0, x0, sw, H - 1 - x0], fill=jitter(s["color"], 20))
                getattr(self, "_draw_" + s["art"])(d, x0, sw, H)
            else:
                d.rectangle([4, 4, sw, H - 5], fill=jitter(s["color"], 20))
                for _ in range(rng.randint(3, 7)):  # stand-in for the flower emblem
                    cx, cy = rng.uniform(0.2, 0.8) * sw, rng.uniform(0.15, 0.6) * H
                    r = rng.uniform(0.04, 0.1) * H
                    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=jitter((235, 200, 40), 25))
            lf = self.rng.choice(self.latin_fonts)
            size = fit_size(self.fonts, lf, H * s.get("label_h", 0.07), "A")
            f = self.fonts.get(lf, size)
            while f.getlength(s["label"]) > (sw - x0) * 0.9 and size > 5:
                size -= 1
                f = self.fonts.get(lf, size)
            bb = self._draw_word(d, img, s["label"], f, (x0 + sw - f.getlength(s["label"])) / 2 + (0 if x0 else 4),
                                 H * 0.9, (240, 240, 240))
            if bb:
                boxes.append(Box(s.get("label_class", s["label"]), *bb))
        province = t["province"]
        urdu = ""
        if "header" in t:
            for h in t["header"] if isinstance(t["header"], list) else [t["header"]]:
                urdu = self._draw_header(d, img, h, W, H, province, fg, boxes) or urdu
        latin_font = rng.choice(self._template_fonts(t))
        tracking = rng.uniform(0.0, 0.08)
        text = "".join(self._draw_row(d, img, r, W, H, latin_font, fg, boxes, tracking) for r in t["rows"])
        return Plate(img, boxes, text, urdu, name, province,
                     meta={"font": Path(latin_font).stem, "verified_template": t.get("verified", False), "fancy": fancy})

    # ------------------------------------------------------------------ augmentation
    def augment(self, p: Plate, strength: float = 1.0) -> Plate:
        rng, nr = self.rng, self.np_rng
        img = np.asarray(p.image).astype(np.float32)
        h, w = img.shape[:2]
        # 1) place on a background with margins
        m = [int(rng.uniform(0.02, 0.18) * strength * s) for s in (w, h, w, h)]
        H2, W2 = h + m[1] + m[3], w + m[0] + m[2]
        base = np.array([rng.randint(20, 230) for _ in range(3)], np.float32)
        bgimg = np.ones((H2, W2, 3), np.float32) * base
        grad = np.linspace(rng.uniform(-40, 0), rng.uniform(0, 40), W2)[None, :, None]
        bgimg = np.clip(bgimg + grad + nr.normal(0, 12, bgimg.shape), 0, 255)
        bgimg[m[1]:m[1] + h, m[0]:m[0] + w] = img
        # 2) perspective + rotation through one homography (applied to boxes too)
        src = np.float32([[m[0], m[1]], [m[0] + w, m[1]], [m[0] + w, m[1] + h], [m[0], m[1] + h]])
        j = rng.choice([0.05, 0.08, 0.13]) * strength
        dst = src + np.float32([[rng.uniform(-j, j) * w, rng.uniform(-j, j) * h] for _ in range(4)])
        ang = np.deg2rad(rng.gauss(0, 6) * strength)
        c = dst.mean(0)
        R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = (dst - c) @ R.T + c
        Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        border = tuple(float(v) for v in base)
        warped = cv2.warpPerspective(bgimg, Hm, (W2, H2), borderMode=cv2.BORDER_CONSTANT, borderValue=border)
        new_boxes = []
        for b in p.boxes:
            pts = np.float32([[b.x0 + m[0], b.y0 + m[1]], [b.x1 + m[0], b.y0 + m[1]],
                              [b.x1 + m[0], b.y1 + m[1]], [b.x0 + m[0], b.y1 + m[1]]])[None]
            q = cv2.perspectiveTransform(pts, Hm)[0]
            x0, y0 = np.clip(q.min(0), 0, [W2 - 1, H2 - 1])
            x1, y1 = np.clip(q.max(0), 0, [W2 - 1, H2 - 1])
            new_boxes.append(Box(b.cls, float(x0), float(y0), float(x1), float(y1)))
        out = warped
        # 3) photometric: shadow, brightness/contrast, colour cast, night, glare, dirt
        if rng.random() < 0.4 * strength:
            g = np.linspace(1.0, rng.uniform(0.45, 0.85), W2)
            out = out * (g[None, :, None] if rng.random() < 0.5 else g[::-1][None, :, None])
        out = out * rng.uniform(0.6, 1.25) + rng.uniform(-35, 35)
        out = out * np.array([rng.uniform(0.88, 1.12) for _ in range(3)], np.float32)
        if rng.random() < 0.15 * strength:  # greyscale cameras
            out = np.repeat(out.mean(2, keepdims=True), 3, axis=2)
        if rng.random() < 0.25 * strength:  # dim plate in the car's shadow
            out = out * rng.uniform(0.3, 0.6)
        elif rng.random() < 0.12 * strength:  # night
            out = out * rng.uniform(0.2, 0.45) + nr.normal(0, 10, out.shape)
            if rng.random() < 0.5:  # headlight glare
                gx, gy = rng.uniform(0, W2), rng.uniform(0, H2)
                yy, xx = np.mgrid[0:H2, 0:W2]
                out = out + 200 * np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (0.25 * W2) ** 2)))[..., None]
        for _ in range(rng.randint(0, int(6 * strength))):  # dirt / mud spots
            cx, cy, r = rng.uniform(0, W2), rng.uniform(0, H2), rng.uniform(2, 0.04 * W2)
            cv2.circle(out, (int(cx), int(cy)), int(r), tuple(float(v) for v in base * 0.6), -1)
        out = np.clip(out + nr.normal(0, rng.uniform(0, 12) * strength, out.shape), 0, 255).astype(np.uint8)
        pil = Image.fromarray(out)
        # 4) blur: gaussian or motion
        r = rng.random()
        if r < 0.3 * strength:
            pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.2) * strength))
        elif r < 0.5 * strength:
            k = rng.choice([5, 7, 9, 11])
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(-30, 30), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            pil = Image.fromarray(cv2.filter2D(np.asarray(pil), -1, ker / max(ker.sum(), 1e-6)))
        # 5) resolution loss + JPEG, final size like real plate crops (~300–600 px wide)
        # Photos are often stretched to a square first, which narrows the plate.
        final_w, squeeze = rng.randint(300, 600), rng.uniform(0.5, 1.0) if rng.random() < 0.55 * strength else 1.0
        if rng.random() < 0.55 * strength:
            lo = rng.randint(80, 220)
            pil = pil.resize((lo, max(8, int(lo * H2 / W2))), Image.BILINEAR)
        pil = pil.resize((int(final_w * squeeze), int(final_w * H2 / W2)), Image.BILINEAR)
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=rng.randint(30, 95))
        pil = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        sx, sy = pil.width / W2, pil.height / H2
        boxes = [Box(b.cls, b.x0 * sx, b.y0 * sy, b.x1 * sx, b.y1 * sy) for b in new_boxes]
        return Plate(pil, boxes, p.text, p.urdu, p.template, p.province, dict(p.meta))

    def yolo_lines(self, p: Plate) -> list[str]:
        W, H = p.image.size
        lines = []
        for b in p.boxes:
            if b.x1 - b.x0 < 1 or b.y1 - b.y0 < 1:
                continue
            cx, cy = (b.x0 + b.x1) / 2 / W, (b.y0 + b.y1) / 2 / H
            bw, bh = (b.x1 - b.x0) / W, (b.y1 - b.y0) / H
            lines.append(f"{self.cls_id[b.cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return lines
