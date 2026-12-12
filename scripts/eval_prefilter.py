r"""Snel eerste filter zonder LightGlue: tel 'wederzijds dichtstbijzijnde' ALIKED-descriptors (met ratio-test en optioneel de
positie-eis) tussen een vangst en elke plank; hoe vaak zit de juiste plank in de top-K? Draait lokaal.

Gebruik: .venv\Scripts\python.exe -I scripts\eval_prefilter.py [aantal_queries=40] [seed=1]
"""
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import matching as M  # noqa: E402
from backend.labs import paths  # noqa: E402

nq = int(sys.argv[1]) if len(sys.argv) > 1 else 40
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
ids = [paths.to_id(p) for p in paths.list_images() if paths.is_cutout(p.name)]
planks = sorted(i for i in ids if paths.role_of(i) == "plank")
fish_p = [paths.fish_of(i) for i in planks]
vangst = sorted(i for i in ids if paths.role_of(i) == "vangst" and paths.fish_of(i) in set(fish_p))
random.Random(seed).shuffle(vangst)
queries = vangst[:nq]
print(f"{len(planks)} planken, {len(queries)} queries (willekeurig, seed {seed})", flush=True)


def feats(i):
    f = M._features(paths.resolve(i), "aliked", 1536, True, True)
    d = f["desc"].float()
    d = torch.nn.functional.normalize(d, dim=1)
    return f["orig"], d, f["axis"]


t0 = time.time()
P = {}
for n, i in enumerate(planks, 1):
    P[i] = feats(i)
    if n % 20 == 0:
        print(f"  planken-features {n}/{len(planks)}  ({time.time() - t0:.0f} s)", flush=True)
Q = {}
for n, i in enumerate(queries, 1):
    Q[i] = feats(i)
print(f"features klaar in {time.time() - t0:.0f} s", flush=True)


def norm_uv(axis, pts):
    u, v = M._norm(axis, np.asarray(pts, dtype=np.float64))
    return np.stack([u, v], 1)


UV = {i: norm_uv(P[i][2], P[i][0]) for i in planks}


def score(q, p, sim_thr, ratio, pos_tol):
    pa, da, axa = Q[q]
    pb, db, axb = P[p]
    s = da @ db.T                                   # cosinus-gelijkenis [Na, Nb]
    top2, idx = s.topk(2, dim=1)
    s_ba = s.argmax(dim=0)                          # voor elke b de beste a
    mutual = s_ba[idx[:, 0]] == torch.arange(len(da))
    d1 = torch.sqrt(torch.clamp(2 - 2 * top2[:, 0], min=1e-9))
    d2 = torch.sqrt(torch.clamp(2 - 2 * top2[:, 1], min=1e-9))
    ok = mutual & (top2[:, 0] > sim_thr) & (d1 / d2 < ratio)
    if pos_tol > 0 and ok.any():
        ia = torch.where(ok)[0]
        ua = norm_uv(axa, pa[ia.numpy()])
        ub = UV[p][idx[ia, 0].numpy()]
        keep = (np.abs(ua - ub) <= pos_tol).all(axis=1)
        return int(keep.sum())
    return int(ok.sum())


KS = (1, 5, 10, 20, 30, 50)
print("\n| variant | recall@1 | @5 | @10 | @20 | @30 | @50 | mediane rang | tijd/query |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
for label, kw in [("mutual-NN, sim>0,7, ratio<0,9", dict(sim_thr=0.7, ratio=0.9, pos_tol=0)),
                  ("mutual-NN, sim>0,8, ratio<0,85", dict(sim_thr=0.8, ratio=0.85, pos_tol=0)),
                  ("mutual-NN, sim>0,8, ratio<0,85 + positie 0,06", dict(sim_thr=0.8, ratio=0.85, pos_tol=0.06)),
                  ("mutual-NN, sim>0,7, ratio<0,9 + positie 0,06", dict(sim_thr=0.7, ratio=0.9, pos_tol=0.06)),
                  ("mutual-NN, sim>0,6, ratio<0,95 + positie 0,10", dict(sim_thr=0.6, ratio=0.95, pos_tol=0.10))]:
    t1 = time.time()
    ranks, owns, others, zero_own = [], [], [], 0
    for q in queries:
        sc = np.array([score(q, p, **kw) for p in planks], dtype=float)
        own = fish_p.index(paths.fish_of(q))
        oth = np.delete(sc, own)
        # pessimistisch bij gelijkspel: andere planken met dezelfde score staan NIET achter de juiste
        ranks.append(1 + int((oth >= sc[own]).sum()))
        owns.append(sc[own]); others.append(oth.max()); zero_own += sc[own] == 0
    ranks = np.array(ranks)
    rec = " | ".join(f"{100 * (ranks <= k).mean():.0f}%" for k in KS)
    print(f"| {label} | {rec} | {np.median(ranks):.0f} | {(time.time() - t1) / len(queries):.1f} s | juiste plank: mediaan {np.median(owns):.0f}, {zero_own} van {len(queries)} met 0 | beste foute: mediaan {np.median(others):.0f} |", flush=True)
print("| (kans) | " + " | ".join(f"{100 * k / len(planks):.0f}%" for k in KS) + f" | {len(planks) / 2:.0f} | |")
