"""Lab 8: lokale features + matching + RANSAC. Alles in originele beeldpixels teruggegeven.

Opties (zie MatchRequest):
- max_side: lange zijde van de kopie waarop features bepaald worden (meer detail = trager)
- use_mask: bij PNG's met alfakanaal (SAM-uitsnede) bijsnijden op het object en keypoints op/nabij de
  contour weggooien (silhouet-artefacten)
- clahe: lokaal contrast normaliseren (verkleint licht/overbelichting-verschillen)
"""
import glob
import hashlib
import os
import pickle
import re
import time
from pathlib import Path

import cv2
import numpy as np
from .. import registry
from . import paths

MAX_KP_SENT = 1500       # maximaal aantal keypoint-stipjes naar de browser
_feat_cache: dict = {}


def _load(path, max_side: int, use_mask: bool, clahe: bool):
    """Geeft (kopie BGR, alfa-masker of None, (orig_w, orig_h), schaal s, offset (ox, oy) in orig px)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Kan {path} niet lezen")
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    alpha = raw[..., 3] if raw.shape[2] == 4 else None
    axis = _body_axis(alpha)
    img = np.ascontiguousarray(raw[..., :3])
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img, alpha=255.0 / np.iinfo(raw.dtype).max)
    h, w = img.shape[:2]
    ox = oy = 0
    if use_mask and alpha is not None:
        ys, xs = np.where(alpha > 0)
        if len(xs):
            x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            img, alpha, ox, oy = img[y1:y2, x1:x2], alpha[y1:y2, x1:x2], int(x1), int(y1)
    ch, cw = img.shape[:2]
    s = min(1.0, max_side / max(ch, cw))
    if s < 1:
        size = (max(1, round(cw * s)), max(1, round(ch * s)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        if alpha is not None:
            alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    mask = None
    if use_mask and alpha is not None:
        k = max(3, round(max(img.shape[:2]) * 0.012))  # ~12 px bij 1024
        mask = cv2.erode((alpha > 127).astype(np.uint8), np.ones((k, k), np.uint8))
    if clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return img, mask, (w, h), s, (ox, oy), axis


NBINS = 40
REGIONS = {  # (u_min, u_max, r_min): u = 0 kop .. 1 staartvin-tip; r = diepte-fractie 0 buik .. 1 rug
    "dorsal": (0.20, 0.85, 0.65),
    "tail": (0.65, 0.84, 0.0),
}


def _body_axis(alpha):
    """Lichaamsas uit het alfa-masker (PCA, originele pixels). Kop = u 0, staart = u 1 (kop = de kant met het diepste lichaam), rug = bovenkant van het beeld.
    Geeft dict of None zonder masker."""
    if alpha is None:
        return None
    ys, xs = np.where(alpha[::4, ::4] > 127)
    if len(xs) < 50:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64) * 4
    c = pts.mean(0)
    _, vec = np.linalg.eigh(np.cov((pts - c).T))
    e1 = vec[:, 1]
    e2 = np.array([-e1[1], e1[0]])
    ed = e2 if e2[1] < 0 else -e2           # richting rug: omhoog in het beeld
    d = pts - c

    def profile(e1_):
        pr = d @ e1_
        lo, hi = float(pr.min()), float(pr.max())
        b = np.minimum(((pr - lo) / max(hi - lo, 1e-9) * NBINS).astype(int), NBINS - 1)
        v = d @ ed
        vmin, vmax = np.full(NBINS, np.nan), np.full(NBINS, np.nan)
        for k in range(NBINS):
            sel = v[b == k]
            if len(sel):
                vmin[k], vmax[k] = sel.min(), sel.max()
        return lo, hi, vmin, vmax

    lo, hi, vmin, vmax = profile(e1)

    # Kop/staart: bij de kop is het lichaam diep (u 0.2-0.35), bij de staartwortel smal (u 0.6-0.78)
    w = vmax - vmin
    if np.nanmean(w[8:15]) < np.nanmean(w[24:31]):   # hi-kant is breder: kop zit aan hi -> omdraaien
        e1 = -e1
        lo, hi, vmin, vmax = profile(e1)
    return {"c": c, "e1": e1, "ed": ed, "lo": lo, "L": max(hi - lo, 1.0), "vmin": vmin, "vmax": vmax}


def _norm(axis, p, flip=False):
    """Originele pixels -> genormaliseerde lichaamscoordinaten (u: 0 kop..1 staart, v: rug-positief, in lichaamslengtes)."""
    d = p - axis["c"]
    u = (d @ axis["e1"] - axis["lo"]) / axis["L"]
    v = (d @ axis["ed"]) / axis["L"]
    return (1 - u, v) if flip else (u, v)


def _in_region(axis, p, region):
    """Boolean per punt: ligt het in de regio (rugschubben / staartwortel)?"""
    u0, u1, r0 = REGIONS[region]
    d = p - axis["c"]
    u = (d @ axis["e1"] - axis["lo"]) / axis["L"]
    v = d @ axis["ed"]
    b = np.clip((u * NBINS).astype(int), 0, NBINS - 1)
    vmin = np.nan_to_num(axis["vmin"])[b]
    vmax = np.nan_to_num(axis["vmax"])[b]
    r = (v - vmin) / np.maximum(vmax - vmin, 1e-9)
    return (u >= u0) & (u <= u1) & (r >= r0) & (r <= 1.0)


def _pos_filter(pa, pb, matches, axa, axb, tol):
    """Welke matches liggen op (ongeveer) dezelfde plek van de vis (genormaliseerd)? Kop/staart is al bepaald;
    voor de zekerheid wordt ook de omgekeerde richting geprobeerd en de beste variant genomen."""
    n = len(matches)
    if tol <= 0 or axa is None or axb is None or n == 0:
        return np.ones(n, dtype=bool), None
    a = np.float64([pa[i] for i, _, _ in matches])
    b = np.float64([pb[j] for _, j, _ in matches])
    ua, va = _norm(axa, a)
    best_ok, best_flip = None, False
    for flip in (False, True):
        ub, vb = _norm(axb, b, flip)
        ok = (np.abs(ua - ub) <= tol) & (np.abs(va - vb) <= tol)
        if best_ok is None or ok.sum() > best_ok.sum():
            best_ok, best_flip = ok, flip
    return best_ok, best_flip


FEAT_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "features"
NO_DISK = os.environ.get("CV_NO_DISK_CACHE") == "1"   # voor tijdmetingen: schijfcache overslaan
FEAT_VERSION = 1         # ophogen als de inhoud van de features verandert (dan worden oude bestanden genegeerd)


def _disk_path(path, method, max_side, use_mask, clahe):
    """Bestandsnaam van de schijfcache: <pad-id>__<hash van mtime, grootte en alle instellingen>.pkl"""
    path = Path(path)
    try:
        name = paths.to_id(path)
    except ValueError:
        name = path.name
    st = path.stat()
    kp = registry.ALIKED_MAX_KP if method == "aliked" else None
    tag = hashlib.sha1(f"{FEAT_VERSION}|{st.st_mtime_ns}|{st.st_size}|{method}|{max_side}|{use_mask}|{clahe}|{kp}".encode()).hexdigest()[:16]
    stem = re.sub(r"[^A-Za-z0-9._()-]+", "_", name)
    return FEAT_DIR / f"{stem}__{tag}.pkl", stem


def _disk_load(path, method, max_side, use_mask, clahe):
    if NO_DISK:
        return None
    try:
        f, _ = _disk_path(path, method, max_side, use_mask, clahe)
        if f.is_file():
            with open(f, "rb") as fh:
                return pickle.load(fh)
    except Exception:  # noqa: BLE001  (kapot of verouderd cachebestand: gewoon opnieuw berekenen)
        pass
    return None


def _disk_save(path, method, max_side, use_mask, clahe, out):
    if NO_DISK:
        return
    try:
        f, stem = _disk_path(path, method, max_side, use_mask, clahe)
        FEAT_DIR.mkdir(parents=True, exist_ok=True)
        for old in FEAT_DIR.glob(f"{glob.escape(stem)}__*.pkl"):   # verouderde varianten van dezelfde foto opruimen
            if old != f and old.name.rsplit("__", 1)[0] == stem:
                old.unlink(missing_ok=True)
        tmp = f.with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(out, fh, protocol=4)
        tmp.replace(f)
    except Exception:  # noqa: BLE001  (schijfcache is een gemak, nooit een reden om te falen)
        pass


def _features(path, method: str, max_side: int, use_mask: bool, clahe: bool):
    key = (str(path), path.stat().st_mtime, method, max_side, use_mask, clahe)
    if key in _feat_cache:
        return _feat_cache[key]
    out = _disk_load(path, method, max_side, use_mask, clahe)
    if out is None:
        out = _compute_features(path, method, max_side, use_mask, clahe)
        _disk_save(path, method, max_side, use_mask, clahe, out)
    _feat_cache[key] = out
    return out


def _compute_features(path, method: str, max_side: int, use_mask: bool, clahe: bool):
    small, mask, size, s, (ox, oy), axis = _load(path, max_side, use_mask, clahe)
    if method in ("orb", "sift"):
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        det = cv2.ORB_create(nfeatures=3000) if method == "orb" else cv2.SIFT_create(nfeatures=3000)
        kps, desc = det.detectAndCompute(gray, mask)  # mask: alleen binnen het object zoeken
        pts_small = np.array([k.pt for k in kps], dtype=np.float32).reshape(-1, 2)
    else:  # aliked + lightglue
        import torch
        aliked = registry.get_aliked()
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            f = aliked(t.to(registry.get_device()))[0]
        pts_small = f.keypoints.cpu().numpy()
        desc = f.descriptors.cpu()
        if mask is not None:
            xi = np.clip(pts_small[:, 0].round().astype(int), 0, mask.shape[1] - 1)
            yi = np.clip(pts_small[:, 1].round().astype(int), 0, mask.shape[0] - 1)
            keep = mask[yi, xi] > 0
            pts_small, desc = pts_small[keep], desc[torch.from_numpy(keep)]
    out = {"orig": pts_small / s + np.array([ox, oy], dtype=np.float32), "small": pts_small, "desc": desc,
           "size": size, "axis": axis, "small_size": (small.shape[1], small.shape[0])}
    return out


def _ratio_matches(da, db, method, ratio):
    norm = cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return []
    pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
    return [(m.queryIdx, m.trainIdx, 1 - m.distance / max(n.distance, 1e-9))
            for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]


def _lightglue(fa, fb, min_score):
    import torch
    lg = registry.get_lightglue()
    dev = registry.get_device()
    if len(fa["small"]) < 2 or len(fb["small"]) < 2:
        return []
    d = {}
    for name, f in (("image0", fa), ("image1", fb)):
        d[name] = {"keypoints": torch.from_numpy(f["small"])[None].float().to(dev),
                   "descriptors": f["desc"][None].to(dev),
                   "image_size": torch.tensor([f["small_size"]], dtype=torch.float32).to(dev)}
    with torch.no_grad():
        out = lg(d)
    m = out["matches"][0].cpu().numpy()
    sc = out["scores"][0].cpu().numpy()
    return [(int(i), int(j), float(s)) for (i, j), s in zip(m, sc) if s >= min_score]


def _ransac(src, dst, geometry: str, px: float):
    need = {"homography": 4, "affine": 3, "fundamental": 8}[geometry]
    if len(src) < need:
        return None
    if geometry == "homography":
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, px)
    elif geometry == "affine":  # gelijkvormigheid (rotatie+schaal+verschuiving): 4 vrijheidsgraden
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=px)
    else:
        _, mask = cv2.findFundamentalMat(src, dst, cv2.FM_RANSAC, px, 0.99)
    return None if mask is None else mask.ravel().astype(bool)


def _sub(f, idx):
    return {**f, "small": f["small"][idx], "desc": f["desc"][idx]}


def run_match(path_a, path_b, method: str, ratio: float, min_score: float, geometry: str, ransac_px: float,
              max_side: int = 1024, use_mask: bool = True, clahe: bool = False, pos_tol: float = 0.0,
              regions: str = "none") -> dict:
    """regions: none | dorsal | tail | both | bonus. "bonus" = hele vis als basis + rug en staartwortel apart
    (eigen lokale RANSAC, vangt buiging op); inliers van alle drie samengevoegd (unieke paren). Met regio's wordt alleen binnen die zones gematcht (A-zone <-> B-zone),
    elke zone met een eigen RANSAC; zonder lichaamsas (geen PNG-uitsnede) valt het terug op de hele foto."""
    t0 = time.perf_counter()
    fa = _features(path_a, method, max_side, use_mask, clahe)
    fb = _features(path_b, method, max_side, use_mask, clahe)
    pa, pb = fa["orig"], fb["orig"]
    axa, axb = fa["axis"], fb["axis"]
    zones = {"both": ["dorsal", "tail"], "dorsal": ["dorsal"], "tail": ["tail"],
             "bonus": ["all", "dorsal", "tail"]}.get(regions, []) if axa and axb else []
    groups = [("all", None, None) if z == "all" else
              (z, np.where(_in_region(axa, pa, z))[0], np.where(_in_region(axb, pb, z))[0]) for z in zones] \
        or [("all", None, None)]

    matches, tags, parts, zinfo = [], [], [], []
    pos_flip = None
    for name, ia, ib in groups:
        ga, gb = (fa, fb) if ia is None else (_sub(fa, ia), _sub(fb, ib))
        m = _lightglue(ga, gb, min_score) if method == "aliked" else _ratio_matches(ga["desc"], gb["desc"], method, ratio)
        if ia is not None:
            m = [(int(ia[i]), int(ib[j]), s) for i, j, s in m]
        ok_pos, flip = _pos_filter(pa, pb, m, axa, axb, pos_tol)
        pos_flip = flip if flip is not None else pos_flip
        inl = np.zeros(len(m), dtype=bool)
        idx = np.where(ok_pos)[0]
        if len(idx):
            src = np.float32([pa[m[k][0]] for k in idx])
            dst = np.float32([pb[m[k][1]] for k in idx])
            mk = _ransac(src, dst, geometry, ransac_px)
            if mk is not None:
                inl[idx] = mk
        matches += m
        tags += [name] * len(m)
        parts.append((inl, ok_pos))
        zinfo.append({"zone": name, "matches": len(m), "inliers": int(inl.sum()),
                      "kp_a": None if ia is None else int(len(ia)), "kp_b": None if ib is None else int(len(ib))})
    inl = np.concatenate([x for x, _ in parts])
    pos_ok = np.concatenate([x for _, x in parts])
    if regions == "bonus" and len(groups) > 1:   # zelfde paar uit meerdere zones: één keer tellen; inlier als het ergens inlier is
        merged: dict = {}
        for (i, j, sc), tg, ok, po in zip(matches, tags, inl, pos_ok):
            e = merged.get((i, j))
            if e is None:
                merged[(i, j)] = [(i, j, sc), tg, bool(ok), bool(po)]
            else:
                if ok and not e[2]:
                    e[1] = tg
                e[2] |= bool(ok)
                e[3] |= bool(po)
        matches = [e[0] for e in merged.values()]
        tags = [e[1] for e in merged.values()]
        inl = np.array([e[2] for e in merged.values()], dtype=bool)
        pos_ok = np.array([e[3] for e in merged.values()], dtype=bool)
    ms = (time.perf_counter() - t0) * 1000

    def kp(p):
        idx = np.linspace(0, len(p) - 1, MAX_KP_SENT).astype(int) if len(p) > MAX_KP_SENT else range(len(p))
        return [[round(float(p[i][0]), 1), round(float(p[i][1]), 1)] for i in idx]

    return {"method": method, "inference_ms": round(ms, 1), "device": registry.get_device(),
            "image_a": {"width": fa["size"][0], "height": fa["size"][1]},
            "image_b": {"width": fb["size"][0], "height": fb["size"][1]},
            "n_keypoints_a": int(len(pa)), "n_keypoints_b": int(len(pb)),
            "keypoints_a": kp(pa), "keypoints_b": kp(pb),
            "n_matches": len(matches), "n_inliers": int(inl.sum()), "n_pos_ok": int(pos_ok.sum()),
            "pos_tol": pos_tol, "pos_flip": pos_flip, "regions": regions, "zones": zinfo,
            "matches": [{"a": [round(float(pa[i][0]), 1), round(float(pa[i][1]), 1)],
                         "b": [round(float(pb[j][0]), 1), round(float(pb[j][1]), 1)],
                         "score": round(s, 3), "inlier": bool(ok), "pos_ok": bool(po), "zone": t}
                        for (i, j, s), ok, po, t in zip(matches, inl, pos_ok, tags)]}
