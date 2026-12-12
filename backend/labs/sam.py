"""Lab 7: SAM 2.1, klik- of box-prompt -> masker-polygoon in originele beeldpixels."""
import time
from PIL import Image
from .. import registry


def run_sam(image_path, model_name: str, points: list, box: list | None) -> dict:
    model = registry.get_sam(model_name)
    with Image.open(image_path) as im:
        w, h = im.size
    kw = {}
    if points:
        # genest = alle punten horen bij ÉÉN object
        kw["points"] = [[[p[0], p[1]] for p in points]]
        kw["labels"] = [[int(p[2]) for p in points]]
    if box:
        kw["bboxes"] = [box]
    t0 = time.perf_counter()
    res = model(str(image_path), verbose=False, **kw)[0]
    ms = (time.perf_counter() - t0) * 1000
    if res.masks is None or not len(res.masks.xy) or len(res.masks.xy[0]) < 3:
        return {"model": model_name, "image": {"width": w, "height": h}, "inference_ms": round(ms, 1), "polygon": None}
    poly = res.masks.xy[0]
    xs, ys = poly[:, 0], poly[:, 1]
    return {"model": model_name, "device": registry.get_device(),
            "image": {"width": w, "height": h}, "inference_ms": round(ms, 1),
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
            "box": [round(float(xs.min()), 1), round(float(ys.min()), 1), round(float(xs.max()), 1), round(float(ys.max()), 1)],
            "area_px": int(res.masks.data[0].sum().item())}
