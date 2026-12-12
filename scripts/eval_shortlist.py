r"""Hoe goed werkt een embedding-shortlist? Per vangst-uitsnede (query) tegen alle plank-uitsneden (bron): op welke rang staat de juiste vis?
Rapporteert recall@K (zit de juiste plankfoto in de top-K?) per model. Draait lokaal (server niet nodig), rekent embeddings uit
en bewaart ze in dezelfde cache als Lab 9.

Gebruik: .venv\Scripts\python.exe -I scripts\eval_shortlist.py [model ...]     (standaard: alle modellen behalve megadescriptor-l384)
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import embeddings as emb  # noqa: E402
from backend.labs import paths  # noqa: E402

models = sys.argv[1:] or ["dinov2-small", "dinov2-base", "clip-b32", "megadescriptor-s224"]
cuts = [p for p in paths.list_images() if paths.is_cutout(p.name)]
ids = [paths.to_id(p) for p in cuts]
planks = [i for i in ids if paths.role_of(i) == "plank"]
vangst = [i for i in ids if paths.role_of(i) == "vangst"]
plank_fish = [paths.fish_of(i) for i in planks]
queries = [q for q in vangst if paths.fish_of(q) in set(plank_fish)]
print(f"{len(planks)} plankfoto's (galerij), {len(vangst)} vangstfoto's, {len(queries)} daarvan met een plankfoto (queries)", flush=True)
KS = (1, 5, 10, 20, 30, 50)

for name in models:
    t0 = time.time()
    emb.ensure(name, cuts)
    mem = emb._get_mem(name)
    t_emb = time.time() - t0
    G = np.stack([mem[i][1] for i in planks])
    ranks = []
    for q in queries:
        s = G @ mem[q][1]
        own = plank_fish.index(paths.fish_of(q))
        ranks.append(1 + int((s > s[own]).sum()))
    ranks = np.array(ranks)
    rec = " | ".join(f"{100 * (ranks <= k).mean():.0f}%" for k in KS)
    print(f"| {name} | {rec} | {np.median(ranks):.0f} | {t_emb:.0f} s |", flush=True)
    np.save(ROOT / "data" / "cache" / f"_ranks_{name}.npy", ranks)

print("\n| (kans) | " + " | ".join(f"{100 * k / len(planks):.0f}%" for k in KS) + f" | {len(planks) / 2:.0f} | |")
print("\nkolommen: model | recall@" + " | recall@".join(map(str, KS)) + " | mediane rang | rekentijd")
