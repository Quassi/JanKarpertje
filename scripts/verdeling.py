r"""Waar op de vis liggen keypoints en matches? Verdeling over lichaamszones (kop / rug / flank / staartwortel / staart)
voor één paar. Server moet draaien.

Gebruik: .venv\Scripts\python.exe -I scripts\verdeling.py <id A> <id B> [min_score] [pos_tol]
Ids zijn paden, bv. plank/uitsnede_plank-618.oni.png vangst/uitsnede_vangst-618.oni(2).png
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import matching as M  # noqa: E402
from backend.labs import paths  # noqa: E402

a, b = sys.argv[1], sys.argv[2]
min_score = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
tol = float(sys.argv[4]) if len(sys.argv) > 4 else 0.06


def zone(axis, pts):
    """kop / rug / flank / staartwortel / staart op basis van u (0 kop..1 staart) en diepte r (0 buik..1 rug)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    d = pts - axis["c"]
    u = (d @ axis["e1"] - axis["lo"]) / axis["L"]
    v = d @ axis["ed"]
    bi = np.clip((u * M.NBINS).astype(int), 0, M.NBINS - 1)
    vmin, vmax = np.nan_to_num(axis["vmin"])[bi], np.nan_to_num(axis["vmax"])[bi]
    r = (v - vmin) / np.maximum(vmax - vmin, 1e-9)
    out = np.empty(len(pts), dtype=object)
    out[:] = "flank"
    out[(u >= 0.2) & (u <= 0.85) & (r >= 0.65)] = "rug"
    out[(u >= 0.65) & (u <= 0.84) & (r < 0.65)] = "staartwortel"
    out[u < 0.2] = "kop"
    out[u > 0.84] = "staart"
    return list(out)


def call(ms, regions="none", use_mask=True, clahe=True, max_side=1536):
    body = {"image_a": a, "image_b": b, "method": "aliked", "geometry": "homography", "min_score": ms,
            "pos_tol": tol, "regions": regions, "max_side": max_side, "use_mask": use_mask, "clahe": clahe}
    return json.load(urllib.request.urlopen(urllib.request.Request(
        "http://localhost:8000/api/match", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))


def axis_of(i):
    raw = cv2.imread(str(paths.resolve(i)), cv2.IMREAD_UNCHANGED)
    return M._body_axis(raw[..., 3])


ZONES = ["kop", "rug", "flank", "staartwortel", "staart"]
ax = {a: axis_of(a), b: axis_of(b)}


def report(label, **kw):
    r = call(**kw)
    za = zone(ax[a], [m["a"] for m in r["matches"]])
    cnt = {z: [0, 0] for z in ZONES}
    for z, m in zip(za, r["matches"]):
        cnt[z][0] += 1
        cnt[z][1] += m["inlier"]
    cells = " | ".join(f"{cnt[z][0]} / {cnt[z][1]}" for z in ZONES)
    print(f"| {label} | {r['n_keypoints_a']} | {r['n_matches']} | {r['n_inliers']} | {cells} |")


print("| instelling | keypoints A | matches | inliers | kop (m/i) | rug (m/i) | flank (m/i) | staartwortel (m/i) | staart (m/i) |")
print("|---|---:|---:|---:|---|---|---|---|---|")
report("standaard (score 0,5, masker aan, CLAHE aan)", ms=min_score)
report("score 0,2", ms=0.2)
report("masker UIT", ms=min_score, use_mask=False)
report("CLAHE UIT", ms=min_score, clahe=False)
report("masker UIT + CLAHE UIT", ms=min_score, use_mask=False, clahe=False)
report("score 0,1 + masker UIT", ms=0.1, use_mask=False)
report("alleen rugzone, score 0,2", ms=0.2, regions="dorsal")
report("alleen rugzone, score 0,1, masker UIT", ms=0.1, regions="dorsal", use_mask=False)
report("2048 px, masker UIT", ms=min_score, use_mask=False, max_side=2048)
