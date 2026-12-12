"""Lab 6: YOLOE-26, zoeken op zelfgekozen woorden. Detectie + segmentatie-polygonen."""
import time
from PIL import Image
from .. import registry


def run_openvocab(image_path, model_name: str, prompts: list[str], conf: float) -> dict:
    model = registry.get_yoloe(model_name, prompts)
    with Image.open(image_path) as im:
        w, h = im.size
    t0 = time.perf_counter()
    res = model.predict(str(image_path), conf=conf, device=registry.get_device(), verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
    dets = []
    for b, poly in zip(res.boxes, polys):
        cid = int(b.cls)
        dets.append({
            "cls_id": cid, "label": prompts[cid] if cid < len(prompts) else res.names[cid],
            "conf": round(float(b.conf), 4),
            "box": [round(float(v), 1) for v in b.xyxy[0].tolist()],
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly] if poly is not None and len(poly) else None,
        })
    dets.sort(key=lambda d: -d["conf"])
    return {"model": model_name, "device": registry.get_device(), "prompts": prompts,
            "image": {"width": w, "height": h}, "inference_ms": round(ms, 1),
            "classes": prompts, "detections": dets}
