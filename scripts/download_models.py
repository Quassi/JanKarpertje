r"""Haalt de modelgewichten op naar models/ (of naar CV_MODELS_DIR), zodat de app op een nieuwe computer met een paar opdrachten draait.

Gebruik:
  .venv\Scripts\python.exe -I scripts\download_models.py                    # set "reid": wat Lab 10 en het uitsnijden nodig hebben
  .venv\Scripts\python.exe -I scripts\download_models.py --set standaard    # reid + YOLO n/s/m voor alle labs + SAM tiny + DINOv2-small
  .venv\Scripts\python.exe -I scripts\download_models.py --set alles        # alles, ook CLIP en MegaDescriptor (tot 1,9 GB)
  .venv\Scripts\python.exe -I scripts\download_models.py --list             # alleen tonen wat er is en wat ontbreekt
  .venv\Scripts\python.exe -I scripts\download_models.py --only sam         # alleen items waarvan de naam dit bevat
Het script toont eerst wat er ontbreekt en hoeveel dat is, en vraagt om bevestiging (--yes slaat die vraag over).
Bestaande bestanden worden nooit opnieuw gedownload. De bestanden worden opgehaald met dezelfde code als de app
(backend/registry.py, backend/labs/embeddings.py), dus ze komen precies op de plek waar de app ze zoekt.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend import registry  # noqa: E402
from backend.labs import embeddings as emb  # noqa: E402

M = registry.MODELS_DIR
SETS = ("reid", "standaard", "alles")
RANK = {s: i for i, s in enumerate(SETS)}          # een item in set "reid" zit ook in "standaard" en "alles"
SIZE_MB = {"n": 6, "s": 22, "m": 48, "l": 50, "x": 113}   # globaal, van de bestanden zoals ze nu op schijf staan
HF_MB = {"dinov2-small": 88, "dinov2-base": 346, "clip-b32": 605, "megadescriptor-s224": 290, "megadescriptor-l384": 1900}
HF_SET = {"dinov2-small": "standaard"}                   # de rest alleen in "alles"


def item(group, name, mb, minset, present, fetch, note=""):
    return {"group": group, "name": name, "mb": mb, "minset": minset, "present": present, "fetch": fetch, "note": note}


def build():
    items = []
    # YOLO26 per taak (alle labs 1-5); n/s/m horen bij "standaard", l/x alleen bij "alles"
    for task in registry.TASKS:
        for name in registry.task_models(task):
            size = name.split("yolo26")[1][0]
            items.append(item("YOLO26", name, SIZE_MB.get(size, 50), "standaard" if size in "nsm" else "alles",
                              lambda n=name: (M / n).exists(), lambda n=name: registry.get_model(n)))
    # YOLOE (open-vocabulary) + de MobileCLIP-tekstencoder die het nodig heeft
    for name in registry.YOLOE_MODELS:
        small = "26s" in name
        items.append(item("YOLOE", name, 29 if small else (67 if "26m" in name else 15), "reid" if small else "alles",
                          lambda n=name: (M / n).exists(), lambda n=name: registry.get_yoloe(n, ["carp", "fish"])))
    items.append(item("YOLOE", "mobileclip2_b.ts", 242, "reid", lambda: (M / "mobileclip2_b.ts").exists(),
                      lambda: registry.get_yoloe("yoloe-26s-seg.pt", ["carp", "fish"]), "tekstencoder voor YOLOE"))
    # SAM 2.1
    for name, mb, minset in (("sam2.1_t.pt", 74, "standaard"), ("sam2.1_s.pt", 185, "alles"), ("sam2.1_b.pt", 154, "reid")):
        items.append(item("SAM 2.1", name, mb, minset, lambda n=name: (M / n).exists(), lambda n=name: registry.get_sam(n)))
    # kornia: ALIKED + LightGlue (landen in <models>/torch/hub/checkpoints via TORCH_HOME)
    ck = M / "torch" / "hub" / "checkpoints"
    items.append(item("kornia", "ALIKED + LightGlue", 48, "reid",
                      lambda: (ck / "aliked-n16.pth").exists() and (ck / "aliked_lightglue_v0-1_arxiv-pth").exists(),
                      lambda: (registry.get_aliked(), registry.get_lightglue())))
    # Hugging Face (Lab 9): DINOv2, CLIP, MegaDescriptor
    for name, cfg in emb.MODELS.items():
        d = M / "hf" / "hub" / ("models--" + cfg["repo"].removeprefix("hf-hub:").replace("/", "--"))
        items.append(item("Hugging Face", name, HF_MB.get(name, 300), HF_SET.get(name, "alles"),
                          lambda d=d: d.is_dir() and any((d / "snapshots").glob("*/*")) if d.is_dir() else False,
                          lambda n=name: emb._load_net(n),
                          "licentie CC BY-NC 4.0 (niet commercieel)" if "megadescriptor" in name else ""))
    return items


def main():
    ap = argparse.ArgumentParser(description="Modelgewichten ophalen")
    ap.add_argument("--set", choices=SETS, default="reid", help="reid (standaard) | standaard | alles")
    ap.add_argument("--only", default="", help="alleen items waarvan de naam dit bevat")
    ap.add_argument("--list", "--dry-run", dest="list", action="store_true", help="alleen tonen, niets downloaden")
    ap.add_argument("--yes", "-y", action="store_true", help="niet om bevestiging vragen")
    a = ap.parse_args()

    chosen = [i for i in build() if RANK[i["minset"]] <= RANK[a.set] and a.only.lower() in i["name"].lower()]
    if not chosen:
        print("Niets gevonden voor deze selectie.")
        return 0
    for i in chosen:
        i["have"] = bool(i["present"]())
    missing = [i for i in chosen if not i["have"]]

    print(f"Gewichten in: {M}\nSet: {a.set}" + (f", filter: '{a.only}'" if a.only else "") + "\n")
    print(f"{'':4}{'groep':14}{'naam':26}{'MB':>6}  opmerking")
    for i in chosen:
        print(f"{'ok' if i['have'] else '--':4}{i['group']:14}{i['name']:26}{i['mb']:>6}  {i['note']}")
    total = sum(i["mb"] for i in missing)
    print(f"\n{len(chosen) - len(missing)} aanwezig, {len(missing)} ontbreken" + (f" (samen ongeveer {total} MB te downloaden)." if missing else "."))
    if not missing:
        return 0
    if a.list:
        return 0
    if not a.yes:
        if not sys.stdin.isatty():
            print("\nGeen toetsenbord beschikbaar om te bevestigen: voeg --yes toe om het toch te doen.")
            return 2
        if input(f"\n{total} MB downloaden? [j/N] ").strip().lower() not in ("j", "ja", "y", "yes"):
            print("Afgebroken.")
            return 1

    failed = []
    t_all = time.time()
    for n, i in enumerate(missing, 1):
        t0 = time.time()
        print(f"\n[{n}/{len(missing)}] {i['group']}: {i['name']} (~{i['mb']} MB) ...", flush=True)
        try:
            i["fetch"]()
            print(f"    klaar in {time.time() - t0:.0f} s" + ("" if i["present"]() else "  (let op: bestand staat niet op de verwachte plek)"), flush=True)
        except Exception as e:  # noqa: BLE001  (één mislukte download mag de rest niet stoppen)
            failed.append(i["name"])
            print(f"    MISLUKT: {type(e).__name__}: {e}", flush=True)
    print(f"\nKlaar in {(time.time() - t_all) / 60:.1f} min. " + (f"Mislukt: {', '.join(failed)}" if failed else "Alles gelukt."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
