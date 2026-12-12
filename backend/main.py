from pathlib import Path
import re
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import registry
from .labs.detect import run_task
from .labs.openvocab import run_openvocab
from .labs.sam import run_sam
from .labs.matching import run_match
from .labs import embeddings as emb
from .labs import reid
from .labs import paths
from .schemas import DetectRequest, EmbedIndexRequest, MatchRequest, OpenVocabRequest, ReidAddRequest, ReidEvalRequest, ReidQueryRequest, SamRequest, SimilarRequest, TextSearchRequest

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "images"
WEB = ROOT / "web"
IMAGES.mkdir(parents=True, exist_ok=True)
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

app = FastAPI(title="JanKarpertje")


def image_path(image_id: str) -> Path:
    p = paths.resolve(image_id)
    if p is None:
        raise HTTPException(404, "Onbekende afbeelding")
    return p


@app.get("/api/images")
def list_images():
    out = []
    idx = paths.date_index()
    for p in paths.list_images():
        i = paths.to_id(p)
        out.append({"id": i, "url": paths.url_of(i), "role": paths.role_of(i), "cutout": paths.is_cutout(i),
                    "fish": paths.fish_of(i), "date": paths.date_of(i, idx)})
    return out


@app.post("/api/images")
async def upload(file: UploadFile = File(...), role: str = ""):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in EXTS:
        raise HTTPException(400, f"Alleen {', '.join(sorted(EXTS))}")
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(file.filename).stem) or "foto"
    folder = IMAGES / role if role in paths.ROLES else IMAGES   # plank/ of vangst/ als de rol bekend is
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{stem}{ext}"
    if (folder / name).exists():
        name = f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
    (folder / name).write_bytes(await file.read())
    i = paths.to_id(folder / name)
    return {"id": i, "url": paths.url_of(i), "role": paths.role_of(i), "cutout": paths.is_cutout(i)}


@app.get("/api/models")
def models():
    return {"device": registry.get_device(), "detect": registry.status(),
            "tasks": {t: registry.task_status(t) for t in registry.TASKS},
            "match": [{"name": n, "desc": d} for n, d in registry.MATCH_METHODS.items()],
            "sam": [{"name": n, "desc": d} for n, d in registry.SAM_MODELS.items()],
            "yoloe": [{"name": n, "desc": d} for n, d in registry.YOLOE_MODELS.items()]}


@app.post("/api/detect")
def detect(req: DetectRequest):
    if req.task not in registry.TASKS:
        raise HTTPException(400, f"Onbekende task; kies uit {', '.join(registry.TASKS)}")
    if req.model not in registry.task_models(req.task):
        raise HTTPException(400, "Onbekend model voor deze task")
    return run_task(image_path(req.image_id), req.task, req.model, req.conf)


@app.post("/api/openvocab")
def openvocab(req: OpenVocabRequest):
    prompts = [p.strip() for p in req.prompts if p.strip()][:30]
    if not prompts:
        raise HTTPException(400, "Geef minstens een woord op")
    if req.model not in registry.YOLOE_MODELS:
        raise HTTPException(400, "Onbekend model")
    return run_openvocab(image_path(req.image_id), req.model, prompts, req.conf)


@app.post("/api/sam")
def sam(req: SamRequest):
    if req.model not in registry.SAM_MODELS:
        raise HTTPException(400, "Onbekend model")
    if not req.points and not req.box:
        raise HTTPException(400, "Geef minstens een punt of een box")
    return run_sam(image_path(req.image_id), req.model, req.points, req.box)


@app.post("/api/match")
def match(req: MatchRequest):
    if req.method not in registry.MATCH_METHODS:
        raise HTTPException(400, "Onbekende methode")
    if req.geometry not in ("homography", "affine", "fundamental"):
        raise HTTPException(400, "geometry: homography, affine of fundamental")
    if req.regions not in ("none", "dorsal", "tail", "both", "bonus"):
        raise HTTPException(400, "regions: none, dorsal, tail, both of bonus")
    if not 256 <= req.max_side <= 4096:
        raise HTTPException(400, "max_side tussen 256 en 4096")
    return run_match(image_path(req.image_a), image_path(req.image_b), req.method, req.ratio,
                     req.min_score, req.geometry, req.ransac_px, req.max_side, req.use_mask, req.clahe, req.pos_tol, req.regions)


def _emb_model(name: str):
    if name not in emb.MODELS:
        raise HTTPException(400, "Onbekend embedding-model")
    return name


@app.get("/api/embed/models")
def embed_models():
    return [{"name": n, "desc": c["desc"], "kind": c["kind"], **emb.status(n)} for n, c in emb.MODELS.items()]


@app.post("/api/embed/index")
def embed_index(req: EmbedIndexRequest):
    return emb.start_index(_emb_model(req.model))


@app.get("/api/embed/status")
def embed_status(model: str):
    return emb.status(_emb_model(model))


@app.post("/api/similar")
def similar(req: SimilarRequest):
    image_path(req.image_id)
    return emb.similar(req.image_id, _emb_model(req.model), max(1, min(req.k, 100)), req.scope)


@app.get("/api/embed/map")
def embed_map(model: str, scope: str = "uitsnede"):
    return emb.embed_map(_emb_model(model), scope)


@app.get("/api/embed/eval")
def embed_eval(model: str):
    return emb.evaluate(_emb_model(model))


@app.post("/api/embed/text")
def embed_text(req: TextSearchRequest):
    return emb.text_search(req.query, max(1, min(req.k, 100)), req.scope)


@app.get("/api/reid/gallery")
def reid_gallery():
    return reid.gallery_summary()


@app.post("/api/reid/seed")
def reid_seed(kind: str = "plank"):
    return reid.seed_gallery(kind)


@app.post("/api/reid/remove")
def reid_remove(image_id: str):
    return reid.remove_from_gallery(image_id)


@app.post("/api/reid/query")
def reid_query(req: ReidQueryRequest):
    image_path(req.image_id)
    if req.shortlist_model != "none":
        _emb_model(req.shortlist_model)
    try:
        return reid.query(req.image_id, req.shortlist_model, max(1, min(req.shortlist_n, 200)), max(1, min(req.top_k, 20)), req.min_inliers, min_score=req.min_score, regions=req.regions, gallery_roles=req.gallery_roles)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/reid/progress")
def reid_progress():
    return reid.progress()


@app.post("/api/reid/warmup")
def reid_warmup():
    return reid.start_warmup()


@app.post("/api/reid/add")
def reid_add(req: ReidAddRequest):
    image_path(req.image_id)
    try:
        return reid.add_to_gallery(req.image_id, req.individual)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/reid/eval")
def reid_eval(req: ReidEvalRequest):
    if req.shortlist_model != "none":
        _emb_model(req.shortlist_model)
    return reid.evaluate(req.shortlist_model, max(1, min(req.shortlist_n, 200)), req.min_inliers, min_score=req.min_score, regions=req.regions, gallery_roles=req.gallery_roles)


THUMBS = ROOT / "data" / "cache" / "thumbs"
THUMBS.mkdir(parents=True, exist_ok=True)


@app.get("/api/thumb/{image_id:path}")
def thumb(image_id: str, w: int = 240):
    """Verkleinde PNG (transparantie blijft) voor snelle weergave van grote foto's."""
    from PIL import Image
    src = image_path(image_id)
    w = max(32, min(w, 800))
    out = THUMBS / f"{w}_{src.parent.name}_{src.stem}_{int(src.stat().st_mtime)}.png"
    if not out.exists():
        with Image.open(src) as im:
            if src.suffix.lower() in (".jpg", ".jpeg"):
                im.draft("RGB", (w * 2, w * 2))
            im = im.convert("RGBA")
            im.thumbnail((w, w))
            im.save(out)
    return FileResponse(out, headers={"Cache-Control": "max-age=3600"})


app.mount("/images", StaticFiles(directory=IMAGES), name="images")
app.mount("/labs", StaticFiles(directory=WEB / "labs"), name="labs")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/{name}.js")
def rootjs(name: str):
    f = WEB / f"{name}.js"
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)
