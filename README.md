# JanKarpertje: proof-of-concept karperherkenning

Lokale webapp (FastAPI + vanilla JS/Tailwind) om te leren hoe beeldherkenning werkt, en tegelijk een proof-of-concept om
**spiegelkarpers te herkennen**: van een **vangstfoto** de bijbehorende **plankfoto** vinden. De plankfoto is de bron: de
eerste foto van de jonge vis, vóór het uitzetten. Een vangstfoto kan jaren later zijn (gegroeid, beschadigd, schubben kwijt).

> **Alleen lokaal draaien.** De app heeft geen login: wie erbij kan, mag uploaden, de galerij wijzigen en alle foto's onder
> `data/images` opvragen, inclusief de EXIF-gegevens (zoals GPS). Zet hem niet open naar een netwerk of het internet.

**Zelf installeren?** Volg de stap-voor-stap instructie in [INSTALLATIE.md](INSTALLATIE.md).

Achtergrond en opdracht: `jankarpertje-brief.md`. Meetresultaten, lessen en mislukte pogingen: `notes/leerlog.md`.

<img src="poster.png" alt="Poster van JanKarpertje" width="600">

## Starten (PowerShell, Windows, Python 3.13, alleen CPU)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
.\.venv\Scripts\python.exe -I scripts\download_models.py      # modelgewichten ophalen (zie hieronder)
uvicorn backend.main:app --reload        # daarna http://localhost:8000
```
CUDA wordt gebruikt als het beschikbaar is; anders draait alles op de processor.

### Modelgewichten ophalen (`scripts/download_models.py`)
Gewichten staan niet in Git. Het script toont eerst wat er ontbreekt en hoeveel dat is, en vraagt om bevestiging (`--yes` slaat dat over).
Bestaande bestanden worden nooit opnieuw gedownload.

| Opdracht | Wat | Ongeveer |
|---|---|---:|
| zonder opties (`--set reid`) | wat Lab 10 en het uitsnijden nodig hebben: YOLOE-small, MobileCLIP, SAM 2.1 base, ALIKED + LightGlue | 0,5 GB |
| `--set standaard` | plus YOLO26 n/s/m voor alle labs, SAM tiny en DINOv2-small | 1,0 GB |
| `--set alles` | alles, ook CLIP en MegaDescriptor (CC BY-NC) | 4,5 GB |
| `--list` | alleen tonen wat er is en wat ontbreekt | |

Alle gewichten komen onder `models/` (`hf/` voor Hugging Face, `torch/` voor ALIKED en LightGlue). Met de omgevingsvariabele
`CV_MODELS_DIR` kun je ze elders bewaren, bijvoorbeeld op een andere schijf.

## Data (staat NIET in Git)
```
data/images/origineel/Karper/plank/    originele plankfoto's, bv. 600.oni.JPG
data/images/origineel/Karper/Vangst/   originele vangstfoto's, bv. 600.oni(2).JPG
data/images/plank/                     uitsneden (transparante PNG): uitsnede_plank_<naam>.png
data/images/vangst/                    uitsneden: uitsnede_vangst_<naam>.png
data/cache/                            embeddings, features, galerij, thumbnails (opnieuw te maken)
models/                                modelgewichten
```
- Image-id = pad relatief aan `data/images`. De **rol** (plank/vangst) komt uit de mapnaam; het **visnummer** is het eerste getal van 2-3 cijfers in de bestandsnaam.
- De opnamedatum komt uit de EXIF van het origineel (`backend/labs/paths.py`).
- **Commit nooit foto's:** een groot deel van de originelen heeft GPS-coördinaten in de EXIF (visplekken). Daarom staat `data/` in `.gitignore`.

## Labs
| Lab | Wat |
|---|---|
| 1 Detectie | YOLO26 (n-x), confidence-slider, klassefilter |
| 2-5 | Segmentatie, pose, classificatie, georiënteerde boxen |
| 6 Open-vocabulary | YOLOE-26: zoeken met tekst ("carp", "fish") |
| 7 SAM | SAM 2.1: klik- of box-prompt, uitsnijden naar transparante PNG |
| 8 Matching | ORB, SIFT of ALIKED+LightGlue, RANSAC; inliers groen, outliers rood; "wat matcht er echt?" met vergrote uitsneden per inlier |
| 9 Embeddings | DINOv2, CLIP, MegaDescriptor: "lijkt op", PCA-kaart, tekstzoeken, meettabel |
| 10 Re-ID | vangstfoto -> uitsnijden -> LightGlue tegen alle plankfoto's -> top-5 individuen met match-lijnen en debug-panel |

**Lab 10 in het kort:** query is altijd een vangstfoto (een plankfoto als query wordt geweigerd); de galerij bestaat uit de plankfoto's.
Standaard: ALIKED + LightGlue, min. match-score 0,5, positie-eis 0,06 (lichaamslengtes), resolutie 1536 px. **Datumfilter:** plankfoto's van
ná de vangstdatum worden overgeslagen (een plankfoto is de eerste foto). Zones (rug en staartwortel) als extra bewijs is optioneel en 3x trager.
Features worden op schijf bewaard (`data/cache/features/`); de knop "Features voorberekenen" vult die voor de hele galerij.
Een zoekactie tegen 156 plankfoto's duurt ongeveer 1 tot 2,5 minuut op de processor.

## Scripts (`.venv\Scripts\python.exe -I scripts\<naam>.py`)
| Script | Doel |
|---|---|
| `make_cutouts.py` | uitsneden in bulk (YOLOE zoekt de vis, SAM 2.1 segmenteert); hervatbaar |
| `eval_matrix.py` | vangst x plank matrix met inliers en top-1 (server moet draaien) |
| `eval_shortlist.py` | hoe goed werkt een embedding-shortlist (recall@K) |
| `eval_prefilter.py` | snel eerste filter met alleen descriptors |
| `profile_cpu.py` | rekentijd per foto en per paar |
| `verdeling.py`, `debug_regions.py`, `foute_matches.py` | diagnose: waar op de vis matcht het, zones, valse matches |

## Stand
Op een kleine testset (8 vissen, 13 vangstfoto's) staat de juiste plankfoto in 9 van 13 gevallen bovenaan. Met alle 156 plankfoto's als
kandidaten wordt de marge tussen de juiste en de beste foute vis klein (bijvoorbeeld 9 tegen 7 inliers), en embeddings zijn als
eerste filter niet bruikbaar (recall@20 ongeveer 30%). Dit is een experiment in ontwikkeling, geen afgerond product; zie `notes/leerlog.md`.

## Licenties
De code in deze repo valt onder de **GNU AGPL-3.0** (zie `LICENSE`). Modelgewichten en foto's worden niet meegeleverd.

`ultralytics` is AGPL-3.0 en MegaDescriptor is CC BY-NC 4.0 (niet commercieel). DINOv2, CLIP, SAM 2.1, kornia en timm hebben ruimere
licenties (voor zover bekend; niet juridisch getoetst). Houd daar rekening mee bij commercieel gebruik.
