"""Labs 1-5: YOLO26-taken (detect, seg, pose, cls, obb). Ruwe JSON in originele beeldpixels."""
import time
from PIL import Image
from .. import registry

COCO_KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"]
# paren van keypoint-indices (0-based) die het skelet vormen
COCO_SKELETON = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8],
                 [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]]


def _r(v, n=1):
    return round(float(v), n)


def _poly_area(poly) -> float:
    a = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2


def run_task(image_path, task: str, model_name: str, conf: float) -> dict:
    model = registry.get_model(model_name)
    with Image.open(image_path) as im:
        w, h = im.size
    t0 = time.perf_counter()
    res = model.predict(str(image_path), conf=conf, device=registry.get_device(), verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    names = res.names
    out = {"task": task, "model": model_name, "device": registry.get_device(),
           "image": {"width": w, "height": h}, "inference_ms": round(ms, 1)}

    if task == "cls":
        p = res.probs
        out["top5"] = [{"cls_id": int(i), "label": names[int(i)].replace("_", " "), "conf": _r(c, 4)}
                       for i, c in zip(p.top5, p.top5conf.tolist())]
        return out

    dets = []
    if task == "obb":
        for b in res.obb:
            cid = int(b.cls)
            dets.append({"cls_id": cid, "label": names[cid], "conf": _r(b.conf, 4),
                         "box": [_r(v) for v in b.xyxy[0].tolist()],
                         "corners": [[_r(x), _r(y)] for x, y in b.xyxyxyxy[0].tolist()]})
    else:
        polys = res.masks.xy if (task == "seg" and res.masks is not None) else None
        kps = res.keypoints if task == "pose" and res.keypoints is not None else None
        for i, b in enumerate(res.boxes):
            cid = int(b.cls)
            d = {"cls_id": cid, "label": names[cid], "conf": _r(b.conf, 4),
                 "box": [_r(v) for v in b.xyxy[0].tolist()]}
            if polys is not None:
                poly = polys[i]
                d["polygon"] = [[_r(x), _r(y)] for x, y in poly]
                d["area_px"] = int(_poly_area(poly)) if len(poly) > 2 else 0
            if kps is not None:
                xy, kc = kps.xy[i].tolist(), kps.conf[i].tolist() if kps.conf is not None else [1.0] * len(kps.xy[i])
                d["keypoints"] = [{"name": COCO_KEYPOINTS[k] if k < len(COCO_KEYPOINTS) else str(k),
                                   "x": _r(x), "y": _r(y), "conf": _r(c, 3)} for k, ((x, y), c) in enumerate(zip(xy, kc))]
            dets.append(d)
    dets.sort(key=lambda d: -d["conf"])
    out["classes"] = sorted({d["label"] for d in dets})
    out["detections"] = dets
    if task == "pose":
        out["skeleton"] = COCO_SKELETON
    return out


def run_detect(image_path, model_name: str, conf: float) -> dict:
    return run_task(image_path, "detect", model_name, conf)
