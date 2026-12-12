r"""Controle van de lichaamsas en zones: tekent kop (rood), staart (blauw), rugzone (groen) en staartwortel-zone (geel)
op alle uitsneden. Schrijft data/cache/regions_debug.png.

Gebruik: .venv\Scripts\python.exe -I scripts\debug_regions.py   (vanuit de projectmap)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import matching as M  # noqa: E402

from backend.labs import paths  # noqa: E402

files = [p for p in paths.list_images() if paths.is_cutout(p.name)]
tiles = []
for f in files:
    raw = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
    alpha = raw[..., 3]
    ax = M._body_axis(alpha)
    im = Image.open(f).convert("RGBA")
    bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
    im = Image.alpha_composite(bg, im).convert("RGB")
    h, w = alpha.shape
    ys, xs = np.mgrid[0:h:8, 0:w:8]
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    inside = alpha[ys.ravel(), xs.ravel()] > 127
    d = ImageDraw.Draw(im, "RGBA")
    for reg, col in (("dorsal", (0, 255, 0, 110)), ("tail", (255, 255, 0, 130))):
        ok = M._in_region(ax, pts, reg) & inside
        for x, y in pts[ok]:
            d.rectangle((x, y, x + 8, y + 8), fill=col)
    head = ax["c"] + ax["e1"] * (ax["lo"])
    tail = ax["c"] + ax["e1"] * (ax["lo"] + ax["L"])
    r = max(w, h) // 40
    d.ellipse((head[0] - r, head[1] - r, head[0] + r, head[1] + r), fill=(255, 0, 0, 255))
    d.ellipse((tail[0] - r, tail[1] - r, tail[0] + r, tail[1] + r), fill=(0, 0, 255, 255))
    im.thumbnail((420, 180))
    t = Image.new("RGB", (420, 196), (20, 20, 30))
    t.paste(im, (0, 0))
    ImageDraw.Draw(t).text((2, 182), f.name.replace("uitsnede_", ""), fill=(255, 255, 255))
    tiles.append(t)
cols = 3
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 424, rows * 200), (20, 20, 30))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 424, (i // cols) * 200))
out = ROOT / "data" / "cache" / "regions_debug.png"
sheet.save(out)
print(out)
