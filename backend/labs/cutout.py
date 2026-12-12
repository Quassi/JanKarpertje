"""Vis uitsnijden: YOLOE (box) + SAM 2.1 (masker) -> RGBA-PNG, bijgesneden op de vis."""
import time
from pathlib import Path

import cv2
import numpy as np

from .. import registry

PROMPTS = ["carp", "fish"]
SAM = "sam2.1_b.pt"


def make_cutout(src: Path, out: Path, box: list | None = None) -> dict:
    """Schrijft `out` (PNG met alfa). Geeft info terug; gooit ValueError als er geen vis is gevonden.
    `box` = [x1, y1, x2, y2] in pixels van de originele foto: dan wordt YOLOE overgeslagen (handmatig herstel)."""
    t0 = time.time()
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)  # pad met spaties/haakjes veilig
    if img is None:
        raise ValueError(f"Kan {src.name} niet lezen")
    h, w = img.shape[:2]
    sam = registry.get_sam(SAM)
    if box is None:
        yoloe = registry.get_yoloe("yoloe-26s-seg.pt", PROMPTS)
        r = yoloe.predict(img, conf=0.05, verbose=False, device=registry.get_device())[0]
        if not len(r.boxes):
            raise ValueError("Geen vis gevonden")
        i = int(r.boxes.conf.argmax())
        box = [float(v) for v in r.boxes.xyxy[i].tolist()]
        conf, label = float(r.boxes.conf[i]), r.names[int(r.boxes.cls[i])]
    else:
        box, conf, label = [float(v) for v in box], 1.0, "handmatig"
    s = sam(img, bboxes=box, verbose=False)[0]
    m = s.masks.data[0].cpu().numpy().astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)  # grootste samenhangende deel
    if n > 2:
        m = (lab == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    ys, xs = np.where(m > 0)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rgba = np.dstack([img, m * 255])[y1:y2, x1:x2]
    ok, buf = cv2.imencode(".png", rgba)
    buf.tofile(str(out))
    return {"label": label, "conf": round(conf, 3), "mask_pct": round(100 * float(m.sum()) / (w * h), 1),
            "seconds": round(time.time() - t0, 1)}
