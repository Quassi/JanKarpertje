"""Meet matching over vaste paren (zelfde vis vs. andere vis) via de lopende API.

Gebruik (server moet draaien):
    .venv\Scripts\python.exe scripts\eval_matching.py [--quick]
"""
import json
import sys
import time
import urllib.request

API = "http://localhost:8000/api/match"
P = "uitsnede_"
SAME = [  # zelfde vis
    ("600 plank~vangst2", P + "plank-600.oni.png", P + "vangst-600.oni(2).png"),
    ("600 plank~vangst3", P + "plank-600.oni.png", P + "vangst-600.oni(3).png"),
    ("618 plank~vangst2", P + "plank-618.oni.png", P + "vangst-618.oni(2).png"),
    ("618 plank~vangst3", P + "plank-618.oni.png", P + "vangst-618.oni(3).png"),
    ("618 vangst2~vangst3", P + "vangst-618.oni(2).png", P + "vangst-618.oni(3).png"),
]
DIFF = [  # andere vis (600 vs 618)
    ("600/618 plank", P + "plank-600.oni.png", P + "plank-618.oni.png"),
    ("600/618 vangst2", P + "vangst-600.oni(2).png", P + "vangst-618.oni(2).png"),
    ("600/618 vangst3", P + "vangst-600.oni(3).png", P + "vangst-618.oni(3).png"),
    ("600p/618v2", P + "plank-600.oni.png", P + "vangst-618.oni(2).png"),
]
CONFIGS = [
    {"label": "sift  basis", "method": "sift"},
    {"label": "aliked basis", "method": "aliked", "min_score": 0.2},
]


def call(a, b, cfg):
    body = {k: v for k, v in cfg.items() if k != "label"}
    body.update(image_a=a, image_b=b)
    req = urllib.request.Request(API, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["n_matches"], r["n_inliers"], r["inference_ms"]


def main():
    cfgs = CONFIGS
    if len(sys.argv) > 2 and sys.argv[1] == "--configs":
        cfgs = json.load(open(sys.argv[2], encoding="utf-8"))
    for cfg in cfgs:
        print(f"\n== {cfg['label']}  {({k: v for k, v in cfg.items() if k != 'label'})}")
        for group, pairs in (("ZELFDE", SAME), ("ANDERS", DIFF)):
            tot = 0
            for name, a, b in pairs:
                try:
                    m, i, ms = call(a, b, cfg)
                    tot += i
                    print(f"  {group:6} {name:20} matches {m:5}  inliers {i:5}  {ms:7.0f} ms", flush=True)
                except Exception as e:
                    print(f"  {group:6} {name:20} FOUT {e}", flush=True)
            print(f"  {group} som inliers: {tot}")


if __name__ == "__main__":
    main()
