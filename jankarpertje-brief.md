# Project brief: JanKarpertje — spelen en leren met beeldherkenning

> Startinstructie voor een Claude Code-sessie in VS Code.
> Doel: een **lokale webapp om mee te spelen en van te leren**. Je klikt op foto's en ziet boxen, maskers, keypoints, matches en gelijkenissen verschijnen.
> Dit is een opstap naar het latere project *Karper Re-ID* (zie `karper-reid-brief.md`), maar staat er los van.
> Werk fase voor fase en vraag bevestiging voordat je aan een volgende fase begint.

---

## 1. Wat we willen

- Een webpagina met een **fotogalerij** en een aantal **"labs"** (tabbladen). Elk lab laat één techniek uit de beeldherkenning zien.
- Je kiest of uploadt een foto, klikt op een lab, en het resultaat wordt **interactief over de foto getekend**: boxen, labels, maskers, punten, lijnen. Elementen kun je hoveren, aan- en uitzetten en filteren.
- Instelbare parameters (confidence, modelgrootte, drempels), zodat je ziet wat er gebeurt als je eraan draait.
- Bij elk lab een korte uitleg ("wat zie je hier, wat moet je proberen").
- Eerst de basis (YOLO), daarna stap voor stap richting segmentatie, keypoint-matching en embeddings. Dat zijn precies de bouwstenen van re-identificatie.

---

## 2. Architectuur

```
Browser (HTML + Tailwind + vanilla JS, <canvas>-overlay)
        │  fetch() JSON
        ▼
FastAPI-backend (Python)
        │
        ├── Model-registry: lazy laden + cachen in geheugen
        │     ├── Ultralytics YOLO26 (detect / seg / pose / cls / obb)
        │     ├── YOLOE-26 (open-vocabulary: zoeken op tekst)
        │     ├── SAM 2.1 (klik-om-te-segmenteren), later SAM 3
        │     ├── Feature matching (ORB / SIFT / ALIKED+LightGlue)
        │     └── Embeddings (DINOv2, CLIP, MegaDescriptor)
        └── Opslag: data/images/ (galerij), data/cache/ (embeddings, resultaten)
```

**Ontwerpprincipe:** de backend geeft **ruwe, gestructureerde JSON** terug (boxcoördinaten, polygonen, keypoints, scores) en **geen plaatjes met getekende resultaten**. De frontend tekent zelf op een canvas-overlay. Daardoor kun je hoveren, togglen, filteren en de drempel live verschuiven zonder opnieuw te rekenen.

**Voorbeeld-response (detectie):**
```json
{
  "model": "yolo26n.pt",
  "image": {"width": 1280, "height": 720},
  "inference_ms": 42.1,
  "detections": [
    {"cls_id": 15, "label": "cat", "conf": 0.91, "box": [x1, y1, x2, y2]}
  ]
}
```

---

## 3. De labs

Volgorde = leerpad. Bouw ze in deze volgorde.

### Lab 1 — Detectie (YOLO26)
- Model: `yolo26n.pt` (nano) tot en met `x`. Kies via een dropdown, zodat je snelheid en kwaliteit kunt vergelijken.
- Getekend: boxen + label + confidence; kleur per klasse.
- Bediening: confidence-slider (client-side filteren), klassefilter, toggle voor labels.
- Toon de inferentietijd.
- *Probeer:* dezelfde foto met n vs. x; drempel omlaag → meer valse detecties; een vis → welke COCO-klasse komt eruit? (Er is geen "carp" in COCO; "fish" ook niet. Dat is leerzaam.)

### Lab 2 — Instance segmentation (YOLO26-seg)
- Maskers als halftransparante polygonen; opacity-slider; per object aan/uit.
- Toon oppervlakte (pixels) en bounding box per object.
- *Probeer:* het verschil tussen een box en een mask bij een schuin liggend object.

### Lab 3 — Pose / keypoints (YOLO26-pose)
- Keypoints + skelet (COCO: 17 punten bij mensen). Hover op een punt toont de naam en confidence.
- *Leerpunt:* een pose-model kent alleen de punten waarop het getraind is. Voor dieren of vissen moet je zelf trainen (later; Ultralytics heeft voorbeelddatasets zoals dog-pose en tiger-pose).

### Lab 4 — Classificatie (YOLO26-cls)
- Top-5 ImageNet-labels met balkjes.
- *Leerpunt:* classificatie = één label voor de hele foto; detectie = wat staat waar.

### Lab 5 — Oriented bounding boxes (YOLO26-obb)
- Gedraaide boxen. Het standaardmodel is getraind op luchtfoto's (DOTA), dus vooral leerzaam.
- *Leerpunt:* een liggende vis past beter in een gedraaide box. Relevant voor later normaliseren.

### Lab 6 — Open-vocabulary (YOLOE-26)
- Tekstveld: typ zelf klassen ("fish, hand, landing net, grass") → detectie + segmentatie op die woorden.
- *Probeer:* "carp" vs. "fish" vs. "mirror carp". Hoe specifiek kan het?

### Lab 7 — Klik-om-te-segmenteren (SAM 2.1)
- **Klik op een object** → masker. Shift-klik = negatief punt (dit hoort er niet bij). Slepen = box-prompt.
- Knop "gebruik YOLO-box als prompt": YOLO vindt het object, SAM maakt er een strak masker van. Dit is precies de toekomstige stap "vis uitsnijden".
- Knop "uitsnijden": toont de uitgesneden vis op een transparante achtergrond (download als PNG).
- Later uitbreiden naar **SAM 3** (tekstprompts zoals "fish"). Check dan eerst de licentie en download-voorwaarden op Hugging Face/GitHub.

### Lab 8 — Lokale features & matching (twee foto's naast elkaar)
- Kies foto A en B (bij voorkeur hetzelfde object vanuit een andere hoek).
- Methoden in een dropdown: **ORB**, **SIFT** (OpenCV), **ALIKED/SuperPoint + LightGlue** (`kornia` of het `lightglue`-package).
- Getekend: keypoints als stipjes, matches als lijnen tussen A en B. Met RANSAC worden **inliers groen en outliers rood**.
- Toon het aantal keypoints, matches en inliers. Slider voor de ratio-test of drempel.
- *Probeer:* hetzelfde object vs. een ander object van dezelfde soort. Het verschil in inliers is de kern van re-ID.

### Lab 9 — Embeddings & "lijkt op"
- Bereken voor de hele galerij een embedding per foto (cachen op schijf).
- Modellen: **DINOv2** (algemeen), **CLIP** (beeld + tekst), **MegaDescriptor-L-384** (`hf-hub:BVRA/MegaDescriptor-L-384`, dieren-re-ID; licentie CC BY-NC 4.0).
- Klik op een foto → **ranglijst van de meest gelijkende foto's** met cosine similarity.
- **2D-kaart** van alle embeddings (PCA, later UMAP/t-SNE) als scatterplot met thumbnails; hover = foto.
- CLIP extra: tekst-zoeken in de galerij ("een vis op gras").
- Optioneel: crop eerst met Lab 7 (alleen het object) en vergelijk de ranglijst met en zonder achtergrond.

### Lab 10 — Mini re-ID pipeline (alles samen)
- Galerij = "bekende individuen" met een naam/id. Query = nieuwe foto.
- Pipeline: YOLOE/SAM uitsnijden → embedding-shortlist (top-20) → LightGlue re-rank → **top-5 kandidaten**, met de match-lijnen zichtbaar.
- Knop "dit is hem / nieuw individu" voegt de query toe aan de galerij.
- Toon per stap wat er gebeurt (debug-panel met tussenresultaten).

### Optioneel / later
- **Webcam-modus** voor Lab 1–3 (live in de browser).
- **Attention/heatmaps** (DINOv2 attention, Grad-CAM): waar kijkt het model naar?
- **Zelf trainen:** een klein YOLO-model fine-tunen op eigen gelabelde foto's (labelen met bijv. Label Studio of CVAT).
- Modelvergelijking naast elkaar (split-view).

---

## 4. Testfoto's — waar halen we ze vandaan?

1. **Eigen foto's** van huis, tuin, huisdieren en straat. Prima voor Lab 1–7.
2. **Ultralytics-voorbeeldfoto's** (`bus.jpg`, `zidane.jpg`) en een paar COCO-validatiefoto's.
3. **Zelfgemaakte mini re-ID-dataset (aanrader!)**. Dit bootst het karperprobleem precies na: kies **8–15 objecten van dezelfde soort die elk een uniek patroon hebben**, en fotografeer elk object **3–5 keer** met andere hoek, belichting, afstand en achtergrond. Ideeën:
   - bananen (de bruine vlekjes zijn uniek), sinaasappels/citroenen
   - kiezelstenen, dennenappels, bladeren
   - schoenzolen, houten planken (nerf), kurken
   - speelkaarten met dezelfde waarde uit verschillende spellen
   - eventueel koi of goudvissen in een vijver of aquarium

   Naamgeving: `<objectid>_<nr>.jpg` (bijv. `banaan03_2.jpg`). Dit is de **ground truth** voor Lab 9 en 10.
4. **Publieke vissendata**: de dataset *Common carp individual identification* (Zenodo, DOI `10.5281/zenodo.7517085`). Klein, echte karpers, met bekende identiteit. Pas downloaden na bevestiging.
5. **Niet:** foto's van internet scrapen (auteursrecht, en geen ground truth).

---

## 5. Stack

- **Python 3.11+**, venv
- `ultralytics` (YOLO26, YOLOE-26, SAM 2.1). Let op: **AGPL-3.0-licentie**, wat prima is voor lokaal gebruik en leren
- `fastapi`, `uvicorn`, `python-multipart`
- `opencv-python` (ORB/SIFT, RANSAC), `kornia` en/of `lightglue`
- `torch`, `torchvision`, `timm` (MegaDescriptor), `transformers` (DINOv2, CLIP) of `open_clip_torch`
- `numpy`, `scikit-learn` (PCA), optioneel `umap-learn`
- Frontend: één `index.html` + `app.js`, Tailwind via CDN, `<canvas>` voor overlays. Geen build-stap.

**Hardware:** werk **CPU-first**. Detecteer CUDA en gebruik de GPU als die er is. Kies kleine modellen als standaard (`n`/`s`). Laat grote modellen (Swin-L, `x`) alleen draaien als je ze expliciet kiest, met een waarschuwing in de UI over de snelheid.

---

## 6. Repo-structuur

```
jankarpertje/
├── README.md
├── jankarpertje-brief.md       # dit document
├── requirements.txt
├── backend/
│   ├── main.py                 # FastAPI-app, routes, static files
│   ├── registry.py             # lazy model loading + cache + device-keuze
│   ├── labs/
│   │   ├── detect.py           # Lab 1, 2, 3, 4, 5 (YOLO26-taken)
│   │   ├── openvocab.py        # Lab 6 (YOLOE)
│   │   ├── sam.py              # Lab 7
│   │   ├── matching.py         # Lab 8
│   │   ├── embeddings.py       # Lab 9
│   │   └── reid.py             # Lab 10
│   └── schemas.py              # Pydantic-modellen voor de JSON
├── web/
│   ├── index.html
│   ├── app.js                  # galerij, tabs, canvas-tekenen
│   └── labs/*.js               # per lab de UI-logica
├── data/
│   ├── images/                 # galerij (niet in git)
│   └── cache/                  # embeddings, keypoints (niet in git)
├── models/                     # gedownloade gewichten (niet in git)
└── notes/
    └── leerlog.md              # wat geprobeerd, wat geleerd
```

**API-endpoints (voorstel):**
| Methode | Pad | Doel |
|---|---|---|
| GET | `/api/images` | galerij-lijst |
| POST | `/api/images` | upload |
| GET | `/api/models` | beschikbare modellen + of ze geladen zijn |
| POST | `/api/detect` | `{image_id, model, task}` → boxen/maskers/keypoints/klassen |
| POST | `/api/openvocab` | `{image_id, prompts: [..]}` |
| POST | `/api/sam` | `{image_id, points: [[x,y,label]], box?}` → masker-polygoon |
| POST | `/api/match` | `{image_a, image_b, method, params}` → keypoints + matches + inliers |
| POST | `/api/embed/index` | embeddings voor de hele galerij (achtergrondtaak, voortgang) |
| POST | `/api/similar` | `{image_id, model, k}` → ranglijst |
| GET | `/api/embed/map` | 2D-projectie voor de scatterplot |
| POST | `/api/reid/query` | volledige pipeline → top-k kandidaten + tussenstappen |

---

## 7. Fasering

| Fase | Inhoud | Klaar wanneer |
|---|---|---|
| 0 | Repo, venv, requirements, FastAPI met static frontend, galerij + upload | `uvicorn` draait, foto's zichtbaar in browser |
| 1 | Lab 1 (detectie) met canvas-overlay, slider, modelkeuze | Boxen zichtbaar en interactief filterbaar |
| 2 | Lab 2–5 (seg, pose, cls, obb) via hetzelfde endpoint | Alle YOLO26-taken werken |
| 3 | Lab 7 (SAM klikken + YOLO-box als prompt + uitsnijden) | Klik → masker → PNG-download |
| 4 | Lab 6 (YOLOE tekstprompts) | Zoeken op zelfgekozen woorden werkt |
| 5 | Lab 8 (matching ORB/SIFT/LightGlue, inliers groen/rood) | Twee foto's naast elkaar met lijnen |
| 6 | Lab 9 (embeddings, ranglijst, 2D-kaart, CLIP-tekstzoeken) | Klik foto → lijkt-op-lijst |
| 7 | Mini re-ID-dataset maken + Lab 10 pipeline | Top-5 op eigen dataset gemeten en getoond |
| 8 | Optioneel: webcam, heatmaps, zelf trainen | Naar keuze |

Na elke fase: README bijwerken en een korte notitie in `notes/leerlog.md`.

---

## 8. Werkafspraken voor Claude Code

- Ontwikkelomgeving: **Windows + VS Code**. Geef PowerShell-commando's (venv activeren: `.\.venv\Scripts\Activate.ps1`). Gebruik `pathlib` voor paden.
- Vraag bevestiging voordat je grote modellen of datasets downloadt (> ~500 MB) en voordat je een CUDA-specifieke torch-build installeert.
- Modellen **lazy laden** en in het geheugen houden. Toon in de UI welk model geladen is en hoeveel tijd een inferentie kostte.
- Coördinaten altijd in **originele beeldpixels** teruggeven; de frontend schaalt naar de weergave.
- Elk lab heeft in de UI een klein **"Wat zie je hier?"**-blok (2–4 zinnen) en een **"Probeer dit"**-lijstje.
- Houd de frontend zonder build-stap (geen npm nodig). Simpel, maar netjes.
- Geen gescrapete internetfoto's.
- Kleine stappen, na elke stap draaibaar.

---

## 9. Hoe dit later aansluit op Karper Re-ID

| JanKarpertje-lab | Wordt in Karper Re-ID |
|---|---|
| Lab 6/7 (YOLOE + SAM) | vis detecteren en uitsnijden |
| Lab 5 (OBB) | oriëntatie normaliseren |
| Lab 8 (LightGlue) | re-ranking op schubpatroon |
| Lab 9 (MegaDescriptor) | shortlist via embeddings |
| Lab 10 | de complete zoekfunctie met top-5 en bevestiging |

---

## Bronnen

- Ultralytics docs (YOLO26, YOLOE, SAM): https://docs.ultralytics.com/models/
- Meta SAM 3: https://ai.meta.com/sam3/ — code: https://github.com/facebookresearch/sam3
- MegaDescriptor-L-384: https://huggingface.co/BVRA/MegaDescriptor-L-384
- WildlifeDatasets / wildlife-tools: https://github.com/WildlifeDatasets/wildlife-datasets
- LightGlue: https://github.com/cvg/LightGlue
- Common carp dataset (Zenodo): https://doi.org/10.5281/zenodo.7517085
