r"""Rekentijd op de processor: features per foto en match per paar, per aantal threads (en optioneel per aantal keypoints).
Draait in-process op de bekende 8 vissen (plank x vangst); controleert ook of top-1 (strikt) gelijk blijft.

Gebruik: .venv\Scripts\python.exe -I scripts\profile_cpu.py [threads,threads,...] [max_keypoints=2048]
Voorbeeld: ... scripts\profile_cpu.py 3,4,5,6,8 2048
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CV_NO_DISK_CACHE", "1")   # anders meten we de schijfcache i.p.v. de berekening

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import registry  # noqa: E402
from backend.labs import matching as M  # noqa: E402
from backend.labs import paths  # noqa: E402

threads = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "3,4,5,6,8").split(",")]
kp = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
FISH = {"600", "602", "604", "606", "607", "609", "613", "618"}
ids = [paths.to_id(p) for p in paths.list_images() if paths.is_cutout(p.name)]
planks = sorted(i for i in ids if paths.role_of(i) == "plank" and paths.fish_of(i) in FISH)
vangst = sorted(i for i in ids if paths.role_of(i) == "vangst" and paths.fish_of(i) in FISH)
print(f"{len(planks)} planken x {len(vangst)} vangsten = {len(planks) * len(vangst)} paren, {kp} keypoints\n")

from kornia.feature import ALIKED, LightGlue  # noqa: E402

registry._models["aliked"] = ALIKED.from_pretrained("aliked-n16", max_num_keypoints=kp, device="cpu").eval()
registry._models["lightglue"] = LightGlue(features="aliked").to("cpu").eval()

print("| threads | features per foto | match per paar | top-1 (strikt) |\n|---:|---:|---:|---:|", flush=True)
for n in threads:
    torch.set_num_threads(n)
    M._feat_cache.clear()
    t0 = time.time()
    for i in planks + vangst:
        M._features(paths.resolve(i), "aliked", 1536, True, True)
    t_feat = (time.time() - t0) / len(planks + vangst)
    t0 = time.time()
    inl = {}
    for q in vangst:
        for p in planks:
            r = M.run_match(paths.resolve(q), paths.resolve(p), "aliked", 0.75, 0.5, "homography", 5.0, 1536, True, True, 0.06, "none")
            inl[(q, p)] = r["n_inliers"]
    t_pair = (time.time() - t0) / len(inl)
    hit = 0
    for q in vangst:
        f = paths.fish_of(q)
        own = max(v for (qq, p), v in inl.items() if qq == q and paths.fish_of(p) == f)
        oth = max(v for (qq, p), v in inl.items() if qq == q and paths.fish_of(p) != f)
        hit += own > oth
    print(f"| {n} | {t_feat:.2f} s | {t_pair:.2f} s | {hit} van {len(vangst)} |", flush=True)
