"""Beeldpaden en rollen.

Image-id = pad relatief aan data/images, met '/' (bv. 'vangst/uitsnede_vangst-600.oni(2).png').
Rol = 'plank' (bronfoto: de jonge vis, eerste foto voor het uitzetten) of 'vangst' (foto die jaren later kan zijn),
bepaald door de eerste map, anders door het voorvoegsel van de bestandsnaam, anders 'overig'.
Mappen die met '_' beginnen (bv. _oud) worden genegeerd.
"""
from pathlib import Path, PurePosixPath
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES = ROOT / "data" / "images"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ROLES = ("plank", "vangst")


def to_id(path: Path) -> str:
    return Path(path).resolve().relative_to(IMAGES.resolve()).as_posix()


def url_of(image_id: str) -> str:
    return "/images/" + quote(image_id, safe="/")


def list_images() -> list[Path]:
    out = []
    for p in sorted(IMAGES.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        if any(part.startswith("_") for part in p.relative_to(IMAGES).parts[:-1]):
            continue
        out.append(p)
    return out


def resolve(image_id: str) -> Path | None:
    """Pad naar het bestand, of None als het niet bestaat of buiten data/images valt."""
    try:
        p = (IMAGES / image_id).resolve()
        p.relative_to(IMAGES.resolve())
    except (ValueError, OSError):
        return None
    return p if p.is_file() else None


def basename(image_id: str) -> str:
    return PurePosixPath(image_id).name


def is_cutout(image_id: str) -> bool:
    b = basename(image_id).lower()
    return b.startswith("uitsnede_") or Path(b).stem.endswith("_uitsnede")


def role_of(image_id: str) -> str:
    parts = PurePosixPath(image_id).parts
    for part in parts[:-1]:
        if part.lower() in ROLES:
            return part.lower()
    name = basename(image_id).lower()
    if name.startswith("uitsnede_"):
        name = name[len("uitsnede_"):]
    for r in ROLES:
        if name.startswith(r):
            return r
    return "overig"


def cut_path_for(image_id: str) -> Path:
    """Waar de uitsnede van een originele foto komt: in de map van de rol (plank/ of vangst/)."""
    role = role_of(image_id)
    folder = IMAGES / role if role in ROLES else IMAGES
    stem = Path(image_id).stem
    if role in ROLES and not stem.lower().startswith(role):
        stem = f"{role}_{stem}"
    return folder / f"uitsnede_{stem}.png"


def core_name(name: str) -> str:
    """Kern van een bestandsnaam voor vergelijken: '02.oni.jpg', 'uitsnede_plank_02.oni.png' en '02_oni_uitsnede.png' -> '02_oni';
    '101.oni (2).JPG' en '101.oni(2).jpg' -> '101_oni_2'."""
    stem = _re.sub(r"\.(jpe?g|png|webp|bmp)$", "", Path(name).name, flags=_re.IGNORECASE)
    stem = _re.sub(r"(uitsnede|plank|vangst)", "", stem, flags=_re.IGNORECASE)
    return _re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def find_existing_cut(image_id: str) -> Path | None:
    """Bestaande uitsnede van deze foto (ook als die onder de oude naam met '-' is opgeslagen), anders None."""
    want = cut_path_for(image_id)
    if want.exists():
        return want
    if want.parent.is_dir():
        key = core_name(want.name)
        for q in want.parent.iterdir():
            if q.is_file() and q.suffix.lower() in EXTS and is_cutout(q.name) and core_name(q.name) == key:
                return q
    return None


def legacy_to_id(name: str) -> str | None:
    """Oude sleutels waren een kale bestandsnaam: zoek het id met dezelfde bestandsnaam (alleen als uniek)."""
    if "/" in name:
        return name if resolve(name) else None
    hits = [to_id(p) for p in list_images() if p.name == name]
    return hits[0] if len(hits) == 1 else None


# ---------- opnamedatum (EXIF van de originele foto) ----------
# Uitsneden hebben geen EXIF; de datum komt van het origineel met dezelfde naam (zonder 'uitsnede_' en extensie),
# ook als dat in een map met _ staat (bv. _oud). Eenmaal gevonden datums worden bewaard in data/cache/photo_dates.json.
import json as _json
import re as _re
import threading as _threading

DFILE = ROOT / "data" / "cache" / "photo_dates.json"
_dlock = _threading.Lock()


def _stem_key(image_id: str) -> str:
    """Sleutel voor de datum-cache: '<rol>/<naam zonder uitsnede_ en zonder plank/vangst-voorvoegsel>'."""
    return f"{role_of(image_id)}/{core_name(basename(image_id))}"


def _exif_date(path: Path) -> str | None:
    """ISO-datum/tijd 'YYYY-MM-DDTHH:MM:SS' uit EXIF (DateTimeOriginal, anders DateTime), of None."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            ex = im.getexif()
            raw = ex.get_ifd(0x8769).get(0x9003) or ex.get_ifd(0x8769).get(0x9004) or ex.get(0x0132)
    except Exception:  # noqa: BLE001
        return None
    m = _re.match(r"(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})", str(raw or ""))
    if not m or m.group(1) == "0000":
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}:{m.group(5)}:{m.group(6)}"


def date_index() -> dict[str, str | None]:
    """stem (kleine letters) -> ISO-datum. Leest alleen originelen die nog niet in de cache staan."""
    with _dlock:
        idx = _json.loads(DFILE.read_text(encoding="utf-8")) if DFILE.exists() else {}
        changed = False
        for p in sorted(IMAGES.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in EXTS or p.name.startswith("uitsnede_"):
                continue
            k = _stem_key(to_id(p))
            if idx.get(k):
                continue
            d = _exif_date(p)
            if d or k not in idx:
                idx[k] = d
                changed = True
        if changed:
            DFILE.write_text(_json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
        return idx


def date_of(image_id: str, idx: dict | None = None) -> str | None:
    idx = date_index() if idx is None else idx
    return idx.get(_stem_key(image_id))


def fish_of(image_id: str) -> str | None:
    m = _re.search(r"(?<!\d)(\d{2,3})(?!\d)", basename(image_id))
    return m.group(1) if m else None


def years_between(d1: str | None, d2: str | None) -> float | None:
    if not d1 or not d2:
        return None
    from datetime import datetime
    a, b = datetime.fromisoformat(d1), datetime.fromisoformat(d2)
    return round(abs((b - a).days) / 365.25, 2)
