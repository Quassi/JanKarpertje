"""Lazy model loading + cache in geheugen + device-keuze."""
from pathlib import Path
import threading

import os  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# Alle gewichten staan onder één map (standaard models/); met CV_MODELS_DIR kun je ze elders bewaren.
MODELS_DIR = Path(os.environ.get("CV_MODELS_DIR") or ROOT / "models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))        # Hugging Face-gewichten (DINOv2, CLIP, MegaDescriptor)
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))  # kornia: ALIKED en LightGlue (models/torch/hub/checkpoints)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_models: dict[str, object] = {}
_lock = threading.Lock()

DETECT_MODELS = {
    "yolo26n.pt": "nano (snelst)",
    "yolo26s.pt": "small",
    "yolo26m.pt": "medium",
    "yolo26l.pt": "large (traag op CPU)",
    "yolo26x.pt": "extra large (zeer traag op CPU)",
}
HEAVY = {"yolo26l.pt", "yolo26x.pt"}

TASKS = ("detect", "seg", "pose", "cls", "obb")
SIZES = {"n": "nano (snelst)", "s": "small", "m": "medium"}


def task_models(task: str) -> dict[str, str]:
    """Modelnamen per taak, bv. yolo26n-seg.pt. Detect heeft ook l en x."""
    if task == "detect":
        return DETECT_MODELS
    return {f"yolo26{k}-{task}.pt": d for k, d in SIZES.items()}


def task_status(task: str) -> list[dict]:
    return [{"name": n, "desc": d, "heavy": n in HEAVY,
             "downloaded": (MODELS_DIR / n).exists(), "loaded": n in _models}
            for n, d in task_models(task).items()]


def get_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_model(name: str):
    """Laad een YOLO-model één keer; gewichten komen in models/."""
    with _lock:
        if name not in _models:
            from ultralytics import YOLO
            path = MODELS_DIR / name
            # Bestaat het bestand niet, dan downloadt ultralytics het naar cwd -> verplaats naar models/
            if path.exists():
                _models[name] = YOLO(str(path))
            else:
                m = YOLO(name)
                src = Path(name)
                if src.exists():
                    src.replace(path)
                _models[name] = m
        return _models[name]


def status() -> list[dict]:
    return [
        {"name": n, "desc": d, "heavy": n in HEAVY,
         "downloaded": (MODELS_DIR / n).exists(), "loaded": n in _models}
        for n, d in DETECT_MODELS.items()
    ]


# ---- YOLOE (open-vocabulary) ----
YOLOE_MODELS = {
    "yoloe-26n-seg.pt": "nano (snelst)",
    "yoloe-26s-seg.pt": "small",
    "yoloe-26m-seg.pt": "medium",
}
_yoloe_prompts: dict[str, tuple] = {}


def get_yoloe(name: str, prompts: list[str]):
    """Laad YOLOE en zet de tekstklassen. De MobileCLIP-tekstencoder wordt door
    ultralytics relatief aan de cwd gezocht/gedownload, dus werken we hier vanuit models/."""
    import os
    from ultralytics import YOLOE
    key = "yoloe:" + name
    with _lock:
        cwd = os.getcwd()
        os.chdir(MODELS_DIR)
        try:
            if key not in _models:
                _models[key] = YOLOE(name)
            m = _models[key]
            if _yoloe_prompts.get(key) != tuple(prompts):
                m.set_classes(prompts, m.get_text_pe(prompts))
                _yoloe_prompts[key] = tuple(prompts)
        finally:
            os.chdir(cwd)
        return m


# ---- SAM 2.1 ----
SAM_MODELS = {
    "sam2.1_t.pt": "tiny (~75 MB, snelst)",
    "sam2.1_s.pt": "small (~185 MB)",
    "sam2.1_b.pt": "base (~160 MB+, nauwkeuriger)",
}


def get_sam(name: str):
    with _lock:
        key = "sam:" + name
        if key not in _models:
            import os
            from ultralytics import SAM
            cwd = os.getcwd()
            os.chdir(MODELS_DIR)  # gewicht wordt relatief aan cwd gezocht/gedownload
            try:
                _models[key] = SAM(name)
            finally:
                os.chdir(cwd)
        return _models[key]


# ---- Lab 8: ALIKED + LightGlue (kornia) ----
MATCH_METHODS = {"orb": "ORB (OpenCV, snel)", "sift": "SIFT (OpenCV)", "aliked": "ALIKED + LightGlue (kornia, neuraal)"}


ALIKED_MAX_KP = 2048     # ook in de sleutel van de schijfcache met features (matching._disk_path)


def get_aliked():
    with _lock:
        if "aliked" not in _models:
            from kornia.feature import ALIKED
            _models["aliked"] = ALIKED.from_pretrained("aliked-n16", max_num_keypoints=ALIKED_MAX_KP, device=get_device()).eval()
        return _models["aliked"]


def get_lightglue():
    with _lock:
        if "lightglue" not in _models:
            from kornia.feature import LightGlue
            _models["lightglue"] = LightGlue(features="aliked").to(get_device()).eval()
        return _models["lightglue"]
