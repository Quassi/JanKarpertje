r"""Maak vis-uitsneden (transparante PNG): YOLOE zoekt de vis ("carp"/"fish"), SAM 2.1 (sam2.1_b.pt) segmenteert hem.

Gebruik (vanuit data/images, project-root of waar dan ook):
  .venv\Scripts\python.exe -I scripts\make_cutouts.py                      # alle originelen onder data/images/origineel
  .venv\Scripts\python.exe -I scripts\make_cutouts.py "6*" "10?.oni*"       # alleen bestandsnamen die passen
  .venv\Scripts\python.exe -I scripts\make_cutouts.py --src "pad\naar\map"  # andere bronmap
  .venv\Scripts\python.exe -I scripts\make_cutouts.py --limit 3             # test met 3 foto's

Rol = mapnaam plank of Vangst (hoofdletters maakt niet uit), anders het voorvoegsel van de bestandsnaam.
De uitsnede komt in data/images/plank/ of data/images/vangst/ als uitsnede_<rol>_<naam>.png.
Bestaande uitsneden (ook onder de oude naam met '-') worden overgeslagen, dus het script is hervatbaar.
Mislukkingen komen in data/cache/cutouts_mislukt.txt.
"""
import fnmatch
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.labs import paths  # noqa: E402
from backend.labs.cutout import make_cutout  # noqa: E402

args = sys.argv[1:]
src = paths.IMAGES / "origineel"
limit = None
patterns = []
while args:
    a = args.pop(0)
    if a == "--src":
        src = Path(args.pop(0))
    elif a == "--limit":
        limit = int(args.pop(0))
    else:
        patterns.append(a)

FAIL = ROOT / "data" / "cache" / "cutouts_mislukt.txt"


def main():
    files = sorted(p for p in src.rglob("*")
                   if p.is_file() and p.suffix.lower() in paths.EXTS and not p.name.startswith("uitsnede_")
                   and (not patterns or any(fnmatch.fnmatch(p.name.lower(), pat.lower()) for pat in patterns)))
    todo = []
    for p in files:
        i = paths.to_id(p) if p.resolve().is_relative_to(paths.IMAGES.resolve()) else None
        # bron buiten data/images: rol uit mapnaam afleiden via een nagebootst pad
        key = i or f"{p.parent.name}/{p.name}"
        if paths.role_of(key) not in paths.ROLES:
            print(f"overslaan (rol onbekend)  {p}")
            continue
        if paths.find_existing_cut(key):
            continue
        todo.append((p, key))
    print(f"{len(files)} originelen gevonden, {len(files) - len(todo)} hebben al een uitsnede, {len(todo)} te doen"
          f"{' (limiet ' + str(limit) + ')' if limit else ''}", flush=True)
    if limit:
        todo = todo[:limit]
    t0, ok, fail = time.time(), 0, 0
    for n, (p, key) in enumerate(todo, 1):
        out = paths.cut_path_for(key)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            info = make_cutout(p, out)
            ok += 1
            eta = (time.time() - t0) / n * (len(todo) - n) / 60
            print(f"[{n}/{len(todo)}] ok   {p.name:26} {info['label']} {info['conf']:.2f} masker {info['mask_pct']:>4}% -> "
                  f"{paths.to_id(out)}  ({info['seconds']}s, nog ~{eta:.0f} min)", flush=True)
        except Exception as e:  # noqa: BLE001  (één mislukte foto mag de rest niet stoppen)
            fail += 1
            print(f"[{n}/{len(todo)}] GEEN {p.name}: {e}", flush=True)
            with open(FAIL, "a", encoding="utf-8") as f:
                f.write(f"{p}\t{e}\n")
    print(f"\nklaar: {ok} uitsneden gemaakt, {fail} mislukt, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
