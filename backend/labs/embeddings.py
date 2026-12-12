"""Lab 9: embeddings per foto (DINOv2, CLIP, MegaDescriptor), cache op schijf, ranglijst, 2D-kaart, tekst-zoeken."""
import pickle
import re
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import registry
from . import paths

ROOT = Path(__file__).resolve().parent.parent.parent
IMAGES = ROOT / "data" / "images"
CACHE = ROOT / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# kind: dino | clip | timm
MODELS = {
    "dinov2-small": {"kind": "dino", "repo": "facebook/dinov2-small", "desc": "DINOv2 small (algemeen, 88 MB)", "size": 224},
    "dinov2-base": {"kind": "dino", "repo": "facebook/dinov2-base", "desc": "DINOv2 base (algemeen, 346 MB)", "size": 224},
    "clip-b32": {"kind": "clip", "repo": "openai/clip-vit-base-patch32", "desc": "CLIP ViT-B/32 (beeld + tekst, 605 MB)", "size": 224},
    "megadescriptor-s224": {"kind": "timm", "repo": "hf-hub:BVRA/MegaDescriptor-S-224",
                            "desc": "MegaDescriptor-S-224 (dieren re-ID, 290 MB, CC BY-NC)", "size": 224},
    "megadescriptor-l384": {"kind": "timm", "repo": "hf-hub:BVRA/MegaDescriptor-L-384",
                            "desc": "MegaDescriptor-L-384 (dieren re-ID, 1,9 GB, CC BY-NC, traag op CPU)", "size": 384},
}
BG = (128, 128, 128)  # achtergrond waar een transparante uitsnede op komt

_nets: dict = {}
_lock = threading.Lock()
_cache_lock = threading.Lock()
_mem: dict[str, dict] = {}                  # model -> {bestandsnaam: (mtime, vec)}
_status: dict[str, dict] = {}


def _dev():
    return registry.get_device()


def _load_net(name: str):
    with _lock:
        if name in _nets:
            return _nets[name]
        import torch
        cfg = MODELS[name]
        if cfg["kind"] == "dino":
            from transformers import AutoModel
            net = AutoModel.from_pretrained(cfg["repo"]).eval().to(_dev())
        elif cfg["kind"] == "clip":
            from transformers import CLIPModel, CLIPTokenizer
            net = CLIPModel.from_pretrained(cfg["repo"]).eval().to(_dev())
            net.tokenizer = CLIPTokenizer.from_pretrained(cfg["repo"])
        else:
            import timm
            net = timm.create_model(cfg["repo"], pretrained=True, num_classes=0).eval().to(_dev())
        _nets[name] = net
        return net


def _open(path: Path) -> Image.Image:
    im = Image.open(path)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.draft("RGB", (1200, 1200))  # snelle JPEG-decode op verkleinde schaal
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, BG)
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def _prep(im: Image.Image, name: str):
    """Resize (lange zijde -> size, met grijze padding naar vierkant) + normaliseren -> tensor [3,S,S]."""
    import torch
    cfg = MODELS[name]
    S = cfg["size"]
    w, h = im.size
    s = S / max(w, h)
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
    canvas = Image.new("RGB", (S, S), BG)
    canvas.paste(im, ((S - im.width) // 2, (S - im.height) // 2))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).permute(2, 0, 1)
    if cfg["kind"] == "clip":
        mean, std = [0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]
    elif cfg["kind"] == "dino":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        mean, std = [0.5] * 3, [0.5] * 3  # MegaDescriptor
    return (x - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def _encode(name: str, paths: list[Path]) -> np.ndarray:
    import torch
    net = _load_net(name)
    kind = MODELS[name]["kind"]
    out = []
    for i in range(0, len(paths), 8):
        x = torch.stack([_prep(_open(p), name) for p in paths[i:i + 8]]).to(_dev())
        with torch.no_grad():
            if kind == "dino":
                o = net(pixel_values=x)
                f = o.pooler_output  # CLS (na layernorm)
            elif kind == "clip":
                f = net.get_image_features(pixel_values=x)
                f = f if torch.is_tensor(f) else f.pooler_output
            else:
                f = net(x)
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        out.append(f.cpu().numpy())
    return np.concatenate(out)


def _cache_path(name):
    return CACHE / f"emb_{name}.pkl"


def _get_mem(name):
    with _cache_lock:
        if name not in _mem:
            p = _cache_path(name)
            mem = pickle.load(open(p, "rb")) if p.exists() else {}
            for k in [k for k in mem if "/" not in k]:   # oude sleutels (kale bestandsnaam) -> relatief pad
                nk = paths.legacy_to_id(k)
                v = mem.pop(k)
                if nk and nk not in mem:
                    mem[nk] = v
            _mem[name] = mem
        return _mem[name]


def _save(name):
    with _cache_lock:
        pickle.dump(_mem[name], open(_cache_path(name), "wb"))


def gallery() -> list[Path]:
    return paths.list_images()


def ensure(name: str, paths_: list[Path], progress=None) -> None:
    """Bereken ontbrekende/verouderde embeddings en cache ze op schijf."""
    mem = _get_mem(name)
    todo = [p for p in paths_ if paths.to_id(p) not in mem or mem[paths.to_id(p)][0] != p.stat().st_mtime]
    for k in range(0, len(todo), 4):
        chunk = todo[k:k + 4]
        vecs = _encode(name, chunk)
        for p, v in zip(chunk, vecs):
            mem[paths.to_id(p)] = (p.stat().st_mtime, v)
        if progress:
            progress(min(len(todo), k + 4), len(todo))
    if todo:
        _save(name)


def start_index(name: str) -> dict:
    st = _status.get(name)
    if st and st["running"]:
        return st
    st = _status[name] = {"model": name, "running": True, "done": 0, "total": 0, "error": None, "seconds": None}

    def job():
        t0 = time.time()
        try:
            paths = gallery()
            ensure(name, paths, lambda d, t: st.update(done=d, total=t))
        except Exception as e:  # noqa: BLE001
            st["error"] = f"{type(e).__name__}: {e}"
        st["seconds"] = round(time.time() - t0, 1)
        st["running"] = False

    threading.Thread(target=job, daemon=True).start()
    return st


def status(name: str) -> dict:
    mem = _get_mem(name)
    st = dict(_status.get(name, {"model": name, "running": False, "done": 0, "total": 0, "error": None, "seconds": None}))
    st["indexed"] = len(mem)
    st["gallery"] = len(gallery())
    return st


def group_of(name: str):
    """Ground truth uit de bestandsnaam: eerste getal van 2-3 cijfers (bv. plank_604.oni -> '604', 02.oni -> '02'), anders None."""
    m = re.search(r"(?<!\d)(\d{2,3})(?!\d)", paths.basename(name))
    return m.group(1) if m else None


def _in_scope(name: str, scope: str) -> bool:
    cut = paths.is_cutout(name)
    return scope == "all" or (scope == "uitsnede" and cut) or (scope == "origineel" and not cut)


def _items(name: str, scope: str):
    mem = _get_mem(name)
    cur = {paths.to_id(p) for p in gallery()}
    return [(n, v[1]) for n, v in sorted(mem.items()) if n in cur and _in_scope(n, scope)]


def similar(image_id: str, name: str, k: int, scope: str) -> dict:
    path = IMAGES / image_id
    ensure(name, [path])  # query zelf altijd beschikbaar
    mem = _get_mem(name)
    q = mem[image_id][1]
    items = [(n, v) for n, v in _items(name, scope) if n != image_id]
    t0 = time.perf_counter()
    if not items:
        return {"model": name, "query": image_id, "results": [], "indexed": len(mem)}
    sims = np.stack([v for _, v in items]) @ q
    order = np.argsort(-sims)[:k]
    qg = group_of(image_id)
    return {"model": name, "query": image_id, "query_group": qg, "ms": round((time.perf_counter() - t0) * 1000, 2),
            "indexed": len(mem), "gallery": len(gallery()),
            "results": [{"id": items[i][0], "url": f"/images/{items[i][0]}", "score": round(float(sims[i]), 4),
                         "group": group_of(items[i][0]), "same": qg is not None and group_of(items[i][0]) == qg}
                        for i in order]}


def embed_map(name: str, scope: str) -> dict:
    from sklearn.decomposition import PCA
    items = _items(name, scope)
    if len(items) < 3:
        return {"model": name, "points": []}
    X = np.stack([v for _, v in items])
    P = PCA(n_components=2).fit(X)
    xy = P.transform(X)
    return {"model": name, "explained": [round(float(v), 3) for v in P.explained_variance_ratio_],
            "points": [{"id": n, "url": f"/images/{n}", "x": round(float(x), 4), "y": round(float(y), 4), "group": group_of(n)}
                       for (n, _), (x, y) in zip(items, xy)]}


def text_search(query: str, k: int, scope: str, name: str = "clip-b32") -> dict:
    import torch
    net = _load_net(name)
    ensure(name, gallery())
    with torch.no_grad():
        tok = net.tokenizer([query], padding=True, return_tensors="pt").to(_dev())
        t = net.get_text_features(**tok)
        t = t if torch.is_tensor(t) else t.pooler_output
        t = torch.nn.functional.normalize(t.float(), dim=-1)[0].cpu().numpy()
    items = _items(name, scope)
    sims = np.stack([v for _, v in items]) @ t
    order = np.argsort(-sims)[:k]
    return {"model": name, "query": query,
            "results": [{"id": items[i][0], "url": f"/images/{items[i][0]}", "score": round(float(sims[i]), 4),
                         "group": group_of(items[i][0])} for i in order]}


def evaluate(name: str) -> dict:
    """Vangst-uitsneden (query) tegen plank-uitsneden (bron): per vangst de rang van de juiste vis (beste foto per vis telt)."""
    ensure(name, gallery())
    items = _items(name, "uitsnede")
    planks = [(n, v) for n, v in items if paths.role_of(n) == "vangst"]   # queries
    vangst = [(n, v) for n, v in items if paths.role_of(n) == "plank"]    # galerij
    rows = []
    for n, v in planks:
        best: dict[str, float] = {}
        for vn, vv in vangst:
            g = group_of(vn)
            best[g] = max(best.get(g, -1.0), float(v @ vv))
        g = group_of(n)
        own = best.get(g)
        others = {a: b for a, b in best.items() if a != g}
        if own is None or not others:
            continue
        og, ov = max(others.items(), key=lambda kv: kv[1])
        rows.append({"query": n, "plank": n, "group": g, "own": round(own, 4), "best_other": round(ov, 4), "best_other_group": og,
                     "margin": round(own - ov, 4), "rank": 1 + sum(1 for x in others.values() if x > own), "of": len(best)})
    return {"model": name, "rows": rows, "top1": sum(r["rank"] == 1 for r in rows), "n": len(rows)}
