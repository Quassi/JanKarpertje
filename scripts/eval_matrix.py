r"""Vangst (query) x plank (bron) matrix met inliers uit Lab 8. Server moet draaien.

Richting: van een vangstfoto de plankfoto (bron, jonge vis) vinden.
Gebruik: .venv\Scripts\python.exe -I scripts\eval_matrix.py [homography|affine|fundamental] [method] [pos_tol] [regions] [min_score] [max_side]
Visnummer = eerste getal van 3 cijfers in de bestandsnaam (bv. vangst-618.oni(2) -> 618).
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import paths  # noqa: E402

geo = sys.argv[1] if len(sys.argv) > 1 else "homography"
method = sys.argv[2] if len(sys.argv) > 2 else "aliked"
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.06
regions = sys.argv[4] if len(sys.argv) > 4 else "none"
min_score = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
max_side = int(sys.argv[6]) if len(sys.argv) > 6 else 1536


def fish(name):
    return re.search(r"(?<!\d)(\d{3})(?!\d)", Path(name).name).group(1)


def call(a, b):
    body = {"image_a": a, "image_b": b, "method": method, "geometry": geo, "min_score": min_score,
            "pos_tol": tol, "regions": regions, "max_side": max_side}
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://localhost:8000/api/match", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r["n_inliers"]


ids = [paths.to_id(p) for p in paths.list_images() if paths.is_cutout(p.name)]
queries = sorted((i for i in ids if paths.role_of(i) == "vangst"), key=lambda n: (fish(n), n))
planks = sorted((i for i in ids if paths.role_of(i) == "plank"), key=lambda n: (fish(n), n))
M = {q: {p: call(q, p) for p in planks} for q in queries}


def short(n):
    n = Path(n).name
    return re.sub(r"^uitsnede_|\.oni|\.png|\s", "", n).replace("vangst", "v").replace("plank", "p").replace("_", "").replace("-", "")


print(f"\n### Inliers per paar  (vangst = rij/query, plank = kolom/bron; model={geo}, methode={method}, pos_tol={tol}, "
      f"zones={regions}, min_score={min_score}, max_side={max_side}); [x] = zelfde vis\n")
print("| vangst / plank | " + " | ".join(short(p) for p in planks) + " |")
print("|---|" + "---:|" * len(planks))
for q in queries:
    cells = [f"**[{M[q][p]}]**" if fish(q) == fish(p) else str(M[q][p]) for p in planks]
    print(f"| {short(q)} | " + " | ".join(cells) + " |")

print("\n### Ranglijst per vangst (hoogste inliers per vis)\n")
print("| vangst | juiste plank: inliers | beste andere plank: inliers (vis) | marge | positie juiste | top-1? |")
print("|---|---:|---:|---:|---:|:---:|")
hit = 0
for q in queries:
    best = {}
    for p in planks:
        best[fish(p)] = max(best.get(fish(p), 0), M[q][p])
    f = fish(q)
    if f not in best:
        continue
    own = best[f]
    others = {k: x for k, x in best.items() if k != f}
    ok_f, ok_i = max(others.items(), key=lambda kv: kv[1])
    pos = 1 + sum(1 for x in others.values() if x >= own)   # pessimistisch: bij gelijkspel staat de juiste NIET voor
    hit += pos == 1
    print(f"| {short(q)} | {own} | {ok_i} ({ok_f}) | {own - ok_i:+d} | {pos} van {len(best)} | {'ja' if pos == 1 else 'NEE'} |")
print(f"\nTop-1 correct: {hit} van {len(queries)}")
