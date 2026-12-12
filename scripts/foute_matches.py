r"""Visuele check: de beste inliers tussen twee uitsnedes als paar uitsneden (patches) naast elkaar.

Let op: geef de ids met map op, bv. vangst/uitsnede_vangst-600.oni(2).png en plank/uitsnede_plank-600.oni.png.
Gebruik: .venv\Scripts\python.exe -I scripts\foute_matches.py <plank> <vangst> [n=12] [pos_tol=0.06]
Schrijft data/cache/check_<a>__<b>.png. Server moet draaien.
"""
import json
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "data" / "images"
a, b = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
tol = float(sys.argv[4]) if len(sys.argv) > 4 else 0.06
body = {"image_a": a, "image_b": b, "method": "aliked", "geometry": "homography", "min_score": 0.2, "pos_tol": tol}
r = json.load(urllib.request.urlopen(urllib.request.Request(
    "http://localhost:8000/api/match", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
print(f"{a} <-> {b}: {r['n_matches']} matches, {r['n_inliers']} inliers")
allin = [m for m in r["matches"] if m["inlier"]]


def spread(key, path):
    """Verdeling van ALLE inliers over de vis: bezette cellen van een 6x3-raster over de bounding box van de uitsnede."""
    al = Image.open(IMG / path).getchannel("A").point(lambda v: 255 if v > 127 else 0)
    x1, y1, x2, y2 = al.getbbox()
    cells = {(min(5, int(6 * (m[key][0] - x1) / (x2 - x1))), min(2, int(3 * (m[key][1] - y1) / (y2 - y1)))) for m in allin}
    cols_ = {c for c, _ in cells}
    return len(cells), len(cols_)


if allin:
    ca, ka = spread("a", a)
    cb, kb = spread("b", b)
    print(f"spreiding inliers (van 18 cellen / 6 kolommen): A {ca} cellen, {ka} kolommen; B {cb} cellen, {kb} kolommen")
ins = sorted((m for m in r["matches"] if m["inlier"]), key=lambda m: -m["score"])[:n]


def comp(p):
    im = Image.open(IMG / p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (128, 128, 128, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


A, B = comp(a), comp(b)
# patch-halve zijde per foto = 6% van de lange zijde van die foto, zodat beide patches ongeveer dezelfde vis-oppervlakte tonen
halfA, halfB = int(0.06 * max(A.size)), int(0.06 * max(B.size))
S = 200                               # weergavegrootte per patch


def patch(im, pt, half):
    x, y = pt
    c = im.crop((int(x - half), int(y - half), int(x + half), int(y + half))).resize((S, S))
    d = ImageDraw.Draw(c)
    d.ellipse((S / 2 - 4, S / 2 - 4, S / 2 + 4, S / 2 + 4), outline=(255, 0, 0), width=2)
    return c


cols = 3
rows = (len(ins) + cols - 1) // cols
W, H = cols * (2 * S + 20), rows * (S + 24) + 120
sheet = Image.new("RGB", (max(W, 900), H), (20, 20, 30))
# bovenaan: beide uitsneden met de gekozen punten
for k, (im, key) in enumerate(((A, "a"), (B, "b"))):
    t = im.copy()
    d = ImageDraw.Draw(t)
    for i, m in enumerate(ins):
        x, y = m[key]
        d.ellipse((x - 40, y - 40, x + 40, y + 40), outline=(255, 255, 0), width=12)
        d.text((x + 50, y - 50), str(i + 1), fill=(255, 255, 0))
    t.thumbnail((440, 110))
    sheet.paste(t, (10 + k * 450, 5))
for i, m in enumerate(ins):
    cx, cy = (i % cols) * (2 * S + 20) + 10, 120 + (i // cols) * (S + 24)
    sheet.paste(patch(A, m["a"], halfA), (cx, cy))
    sheet.paste(patch(B, m["b"], halfB), (cx + S + 4, cy))
    ImageDraw.Draw(sheet).text((cx, cy + S + 4), f"#{i+1} score {m['score']}", fill=(255, 255, 255))
out = ROOT / "data" / "cache" / f"check_{Path(a).stem}__{Path(b).stem}.png"  # a/b zijn ids (paden)
sheet.save(out)
print(out)
