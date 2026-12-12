"""Lab 10: mini re-ID pipeline.

Richting: de PLANKFOTO is de bron (jonge vis, eerste foto voor het uitzetten), een VANGSTFOTO kan jaren later zijn.
Query = een vangstfoto; de galerij bevat de plankfoto's (individu-id = visnummer). Gezocht wordt de plankfoto.
Optioneel kunnen bevestigde vangsten als extra tijdpunt in de galerij komen (gallery_roles).

Galerij = afbeelding-id (pad) -> individu-id, opgeslagen in data/cache/reid_gallery.json.
Query -> (uitsnijden indien nodig) -> embedding-shortlist -> LightGlue re-rank -> top-k individuen.
"""
import json
import threading
import time
from pathlib import Path

from . import embeddings as emb
from . import paths
from .cutout import make_cutout
from .matching import _features as _matching_features
from .matching import run_match

ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES = paths.IMAGES
GFILE = ROOT / "data" / "cache" / "reid_gallery.json"
_lock = threading.Lock()
_progress = {"running": False, "kind": "", "done": 0, "total": 0, "started": 0.0, "error": None, "label": ""}


def progress() -> dict:
    """Voortgang van de lopende zoekactie of voorberekening (voor de UI)."""
    p = dict(_progress)
    el = time.time() - p["started"] if p["running"] else 0.0
    p["elapsed"] = round(el, 1)
    p["eta"] = round(el / p["done"] * (p["total"] - p["done"]), 1) if p["running"] and p["done"] else None
    return p


def _begin(kind: str, total: int, label: str = "") -> None:
    _progress.update(running=True, kind=kind, done=0, total=total, started=time.time(), error=None, label=label)


def start_warmup() -> dict:
    """Features (ALIKED, standaardinstellingen van Lab 10) van de hele galerij vooraf berekenen en op schijf bewaren."""
    if _progress["running"]:
        return progress()
    ids = sorted(load_gallery())
    _begin("warmup", len(ids), "features galerij")

    def job():
        try:
            for i in ids:
                matching_features(paths.resolve(i))
                _progress["done"] += 1
        except Exception as e:  # noqa: BLE001
            _progress["error"] = f"{type(e).__name__}: {e}"
        _progress["running"] = False

    threading.Thread(target=job, daemon=True).start()
    return progress()


def matching_features(path):
    """Features met dezelfde instellingen als de query (ALIKED, max_side 1536, masker aan, CLAHE aan)."""
    return _matching_features(path, "aliked", 1536, True, True)


def _group(name: str):
    return emb.group_of(name)


def _migrate(d: dict) -> dict:
    """Oude sleutels (kale bestandsnaam) omzetten naar een pad-id; onvindbare sleutels vervallen."""
    out = {}
    for k, v in d.items():
        nk = paths.legacy_to_id(k)
        if nk:
            out[nk] = v
    return out


# ---------- galerij ----------
def load_gallery() -> dict[str, str]:
    with _lock:
        if GFILE.exists():
            g = _migrate(json.loads(GFILE.read_text(encoding="utf-8")))
        else:  # eerste keer: plank-uitsneden (bron) als bekende individuen, met het visnummer uit de bestandsnaam
            g = {paths.to_id(p): _group(p.name) for p in paths.list_images()
                 if paths.is_cutout(p.name) and paths.role_of(paths.to_id(p)) == "plank" and _group(p.name)}
            GFILE.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")
        return {k: v for k, v in g.items() if paths.resolve(k)}


def _save(g: dict) -> None:
    with _lock:
        GFILE.write_text(json.dumps(g, indent=1, ensure_ascii=False), encoding="utf-8")


def gallery_summary() -> dict:
    g = load_gallery()
    inds: dict[str, list[dict]] = {}
    for img, ind in g.items():
        inds.setdefault(ind, []).append({"id": img, "role": paths.role_of(img)})
    return {"images": len(g), "individuals": [
        {"id": k, "images": [x["id"] for x in sorted(v, key=lambda x: (x["role"] != "plank", x["id"]))],
         "roles": [x["role"] for x in sorted(v, key=lambda x: (x["role"] != "plank", x["id"]))]}
        for k, v in sorted(inds.items())]}


def seed_gallery(kind: str) -> dict:
    """kind = 'plank' | 'vangst' | 'alles': vul (of vul aan) uit de uitsneden; individu = visnummer in de bestandsnaam."""
    g = load_gallery()
    for p in paths.list_images():
        i = paths.to_id(p)
        if not paths.is_cutout(i) or (kind != "alles" and paths.role_of(i) != kind):
            continue
        if _group(p.name):
            g.setdefault(i, _group(p.name))
    _save(g)
    return gallery_summary()


def remove_from_gallery(image_id: str) -> dict:
    g = load_gallery()
    g.pop(image_id, None)
    _save(g)
    return gallery_summary()


def add_to_gallery(image_id: str, individual: str) -> dict:
    individual = individual.strip()
    if not individual:
        raise ValueError("Geef een individu-id op")
    path = ensure_cutout(image_id)[0]
    g = load_gallery()
    g[paths.to_id(path)] = individual
    _save(g)
    return gallery_summary()


# ---------- pipeline ----------
def ensure_cutout(image_id: str) -> tuple[Path, dict]:
    """Geeft pad naar een uitsnede-PNG. Is de afbeelding al een uitsnede dan niets doen; anders uitsnijden
    (naar plank/ of vangst/, afhankelijk van de rol)."""
    src = paths.resolve(image_id)
    if src is None:
        raise ValueError("Onbekende afbeelding")
    if paths.is_cutout(image_id):
        return src, {"done": False, "reason": "is al een uitsnede"}
    out = paths.find_existing_cut(image_id) or paths.cut_path_for(image_id)  # zelfde conventie als het bulkscript
    if out.exists():
        return out, {"done": False, "reason": "uitsnede bestond al"}
    out.parent.mkdir(parents=True, exist_ok=True)
    info = make_cutout(src, out)
    return out, {"done": True, **info}


def query(image_id: str, shortlist_model: str, shortlist_n: int, top_k: int, min_inliers: int,
          max_side: int = 1536, geometry: str = "homography", pos_tol: float = 0.06,
          min_score: float = 0.5, regions: str = "none", gallery_roles: list[str] | None = None) -> dict:
    roles = set(gallery_roles or ["plank"])
    # De plankfoto is de bron (hoort in de galerij). Als query zoeken we de plankfoto bij een vangstfoto; plank tegen plank
    # vergelijken is niet de bedoeling en zou alleen de meest gelijkende andere plankfoto geven.
    if paths.role_of(image_id) == "plank":
        raise ValueError("Dit is een plankfoto (de bron) en die zit in de galerij. Kies een vangstfoto als query.")
    steps = []
    t_all = time.perf_counter()

    # 1. uitsnijden
    t0 = time.perf_counter()
    qpath, cut = ensure_cutout(image_id)
    qid = paths.to_id(qpath)
    steps.append({"step": "1. Uitsnijden (YOLOE + SAM)", "ms": round((time.perf_counter() - t0) * 1000), "detail": cut})

    allg = load_gallery()
    gal = {k: v for k, v in allg.items() if k != qid and paths.role_of(k) in roles}  # query niet met zichzelf vergelijken
    if not gal:
        raise ValueError("De galerij is leeg (voor deze selectie). Vul de galerij met plankfoto's.")

    # Datumfilter (altijd aan): een plankfoto is de eerste foto van de vis, vóór het uitzetten. Een plankfoto van NA de
    # vangstdatum kan dus niet bij deze vangst horen en wordt overgeslagen (alleen als beide datums bekend zijn, op dagniveau).
    dates = paths.date_index()
    qday = (paths.date_of(qid, dates) or "")[:10]
    skipped_date = 0
    if qday:
        for k in [k for k in gal if paths.role_of(k) == "plank"]:
            d = (paths.date_of(k, dates) or "")[:10]
            if d and d > qday:
                del gal[k]
                skipped_date += 1
        if not gal:
            raise ValueError("Alle plankfoto's in de galerij zijn van na de datum van deze vangstfoto; dat kan niet kloppen. Controleer de opnamedatum.")

    # 2. embedding-shortlist
    t0 = time.perf_counter()
    cand = list(gal)
    emb_scores: dict[str, float] = {}
    if shortlist_model != "none":
        emb.ensure(shortlist_model, [qpath] + [paths.resolve(c) for c in cand])
        mem = emb._get_mem(shortlist_model)
        qv = mem[qid][1]
        emb_scores = {c: float(mem[c][1] @ qv) for c in cand}
        cand = sorted(cand, key=lambda c: -emb_scores[c])[:max(1, shortlist_n)]
        detail = {"model": shortlist_model, "gallery": len(gal), "kept": len(cand),
                  "kept_individuals": len({gal[c] for c in cand}), "individuals": len(set(gal.values()))}
    else:
        detail = {"model": "geen (alle galerij-foto's)", "gallery": len(gal), "kept": len(cand),
                  "kept_individuals": len(set(gal.values())), "individuals": len(set(gal.values()))}
    detail["datumfilter: plankfoto's van na de vangst overgeslagen"] = skipped_date if qday else "vangstdatum onbekend, geen filter"
    steps.append({"step": "2. Embedding-shortlist", "ms": round((time.perf_counter() - t0) * 1000), "detail": detail})

    # 3. LightGlue re-rank
    t0 = time.perf_counter()
    rows = []
    _begin("query", len(cand), paths.basename(qid))
    try:
        for c in cand:
            r = run_match(qpath, paths.resolve(c), "aliked", 0.75, min_score, geometry, 5.0, max_side, True, True, pos_tol, regions)
            rows.append({"id": c, "individual": gal[c], "embed": round(emb_scores[c], 4) if c in emb_scores else None,
                         "matches": r["n_matches"], "inliers": r["n_inliers"], "result": r})
            _progress["done"] += 1
    finally:
        _progress["running"] = False
    steps.append({"step": "3. LightGlue re-rank (ALIKED)", "ms": round((time.perf_counter() - t0) * 1000),
                  "detail": {"pairs": len(rows), "geometry": geometry, "max_side": max_side, "positie-tolerantie": pos_tol,
                             "min. match-score": min_score, "zones": regions, "galerij-rollen": sorted(roles)}})

    # 4. per individu: beste foto telt
    best: dict[str, dict] = {}
    for r in rows:
        if r["individual"] not in best or r["inliers"] > best[r["individual"]]["inliers"]:
            best[r["individual"]] = r
    ranked = sorted(best.values(), key=lambda r: -r["inliers"])
    per_ind_photos: dict[str, list] = {}
    for r in rows:
        per_ind_photos.setdefault(r["individual"], []).append(
            {"id": r["id"], "role": paths.role_of(r["id"]), "inliers": r["inliers"], "matches": r["matches"], "embed": r["embed"]})
    plank_of = {}  # individu -> plankfoto (bron), voor weergave
    for k, v in allg.items():
        if paths.role_of(k) == "plank":
            plank_of.setdefault(v, k)

    idx = paths.date_index()
    qdate = paths.date_of(qid, idx)
    top = []
    for rk, r in enumerate(ranked[:top_k], 1):
        res = r["result"]
        ms = [m for m in res["matches"] if m["inlier"]] + [m for m in res["matches"] if not m["inlier"]][:40]
        pl = plank_of.get(r["individual"])
        top.append({"rank": rk, "individual": r["individual"], "image": r["id"], "url": paths.url_of(r["id"]),
                    "plank": pl, "plank_url": paths.url_of(pl) if pl else None,
                    "plank_date": paths.date_of(pl, idx) if pl else None,
                    "years": paths.years_between(paths.date_of(pl, idx), qdate) if pl else None,
                    "inliers": r["inliers"], "matches": r["matches"], "embed": r["embed"],
                    "photos": sorted(per_ind_photos[r["individual"]], key=lambda p: -p["inliers"]),
                    "match": {"image_a": res["image_a"], "image_b": res["image_b"], "matches": ms}})
    best_in = ranked[0]["inliers"] if ranked else 0
    second = ranked[1]["inliers"] if len(ranked) > 1 else 0
    verdict = "bekend" if best_in >= min_inliers else "nieuw"
    steps.append({"step": "4. Beslissing", "ms": 0, "detail": {"beste inliers": best_in, "tweede": second,
                                                               "drempel": min_inliers, "uitkomst": verdict}})
    qg = _group(qpath.name)
    return {"query": qid, "query_url": paths.url_of(qid), "query_role": paths.role_of(qid), "query_date": qdate, "query_group": qg,
            "verdict": verdict, "threshold": min_inliers, "top": top, "steps": steps,
            "total_ms": round((time.perf_counter() - t_all) * 1000),
            "correct_top1": (qg is not None and bool(ranked) and ranked[0]["individual"] == qg) if qg else None}


def evaluate(shortlist_model: str, shortlist_n: int, min_inliers: int, query_kind: str = "vangst",
             min_score: float = 0.5, regions: str = "none", gallery_roles: list[str] | None = None) -> dict:
    """Elke <query_kind>-uitsnede (standaard vangst) die niet in de galerij zit als query tegen de galerij
    (standaard de plankfoto's); rang van het juiste individu."""
    roles = set(gallery_roles or ["plank"])
    rows = []
    g = load_gallery()
    groups = {v for k, v in g.items() if paths.role_of(k) in roles}
    for p in paths.list_images():
        i = paths.to_id(p)
        if not paths.is_cutout(i) or paths.role_of(i) != query_kind or i in g:
            continue
        qg = _group(p.name)
        if qg is None or qg not in groups:
            continue
        r = query(i, shortlist_model, shortlist_n, 99, min_inliers, min_score=min_score,
                  regions=regions, gallery_roles=list(roles))
        order = [t["individual"] for t in r["top"]]
        own = next((t["inliers"] for t in r["top"] if t["individual"] == qg), 0)
        other = max((t["inliers"] for t in r["top"] if t["individual"] != qg), default=0)
        # pessimistisch bij gelijkspel: individuen met evenveel inliers als de juiste staan NIET erachter
        rank = 1 + sum(1 for t in r["top"] if t["individual"] != qg and t["inliers"] >= own) if qg in order else None
        pl = next((k for k, v in g.items() if v == qg and paths.role_of(k) == "plank"), None)
        rows.append({"query": i, "date": paths.date_of(i), "years": paths.years_between(paths.date_of(pl), paths.date_of(i)) if pl else None,
                     "group": qg, "rank": rank, "of": len(order), "own": own, "best_other": other,
                     "verdict": r["verdict"], "ms": r["total_ms"]})
    return {"rows": rows, "n": len(rows), "top1": sum(1 for x in rows if x["rank"] == 1),
            "top5": sum(1 for x in rows if x["rank"] and x["rank"] <= 5),
            "shortlist": shortlist_model, "shortlist_n": shortlist_n}
