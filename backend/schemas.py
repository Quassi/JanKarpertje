from pydantic import BaseModel


class DetectRequest(BaseModel):
    image_id: str
    model: str = "yolo26n.pt"
    conf: float = 0.05  # lage ondergrens: de UI filtert client-side met de slider
    task: str = "detect"  # detect | seg | pose | cls | obb


class OpenVocabRequest(BaseModel):
    image_id: str
    prompts: list[str]
    model: str = "yoloe-26s-seg.pt"
    conf: float = 0.05


class SamRequest(BaseModel):
    image_id: str
    model: str = "sam2.1_t.pt"
    points: list[list[float]] = []  # [[x, y, label]], label 1 = hoort erbij, 0 = hoort er niet bij
    box: list[float] | None = None  # [x1, y1, x2, y2]


class MatchRequest(BaseModel):
    image_a: str
    image_b: str
    method: str = "sift"          # orb | sift | aliked
    ratio: float = 0.75           # Lowe ratio-test (orb/sift)
    min_score: float = 0.2        # LightGlue-score ondergrens (aliked)
    geometry: str = "homography"  # homography | affine | fundamental
    ransac_px: float = 5.0
    max_side: int = 1536          # resolutie waarop features bepaald worden
    use_mask: bool = True         # PNG-alfa: bijsnijden + keypoints op de rand weggooien
    clahe: bool = True            # lokaal contrast normaliseren
    regions: str = "none"         # none | dorsal | tail | both: alleen in die zones van de vis matchen
    pos_tol: float = 0.0          # max. positieverschil (in lichaamslengtes) tussen gematchte punten; 0 = uit


class EmbedIndexRequest(BaseModel):
    model: str = "dinov2-small"


class SimilarRequest(BaseModel):
    image_id: str
    model: str = "dinov2-small"
    k: int = 12
    scope: str = "uitsnede"  # uitsnede | origineel | all


class TextSearchRequest(BaseModel):
    query: str
    k: int = 12
    scope: str = "all"


class ReidQueryRequest(BaseModel):
    image_id: str
    shortlist_model: str = "none"   # none | dinov2-small | ... (embeddings-model voor de shortlist)
    shortlist_n: int = 20
    top_k: int = 5
    min_inliers: int = 12           # onder deze drempel: "waarschijnlijk nieuw individu"
    min_score: float = 0.5          # LightGlue-score ondergrens
    regions: str = "none"           # none | bonus: rug en staartwortel als extra bewijs (3x trager)
    gallery_roles: list[str] = ["plank"]   # welke galerij-foto's meedoen: plank (bron) en/of vangst (tijdsketen)


class ReidAddRequest(BaseModel):
    image_id: str
    individual: str


class ReidEvalRequest(BaseModel):
    shortlist_model: str = "none"
    shortlist_n: int = 20
    min_inliers: int = 12
    min_score: float = 0.5
    regions: str = "none"
    gallery_roles: list[str] = ["plank"]
