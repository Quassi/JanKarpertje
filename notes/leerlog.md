# Leerlog

## Fase 0-1
- Backend geeft ruwe JSON in beeldpixels; de frontend schaalt en filtert (slider = geen nieuwe inferentie).
- Backend vraagt conf=0.05 op, UI-slider filtert daarboven.
- yolo26n op CPU: eerste aanroep ~11 s (modeldownload + laden), daarna veel sneller.

## Lab 6 (YOLOE) — voorgetrokken
- COCO-YOLO ziet de vis als bird/banana/sheep (geen visklasse). YOLOE met "fish" vindt hem (conf 0.34), "carp" 0.83, "mirror carp" 0.83 op img04.
- Verrassing: "carp"/"mirror carp" scoort veel hoger dan het generieke "fish". Specifiekere woorden werken hier beter.
- Teksten worden alleen opnieuw geëncodeerd als de woorden veranderen (cache per model).

## Fase 2 (Lab 2-5)
- cls op de vissenfoto's: ImageNet kent wél vissen. img04 -> tench 0.93, img02 -> barracouta 0.81. Classificatie 'weet' dus meer over vis dan COCO-detectie (die zei bird/sheep).
- seg geeft oppervlak via polygoon (shoelace); masker vs. box-oppervlak laat zien hoeveel lucht in een box zit.
- pose: alleen 17 mensenpunten; obb: DOTA-luchtfoto's, op gewone foto's vrijwel niets (img04: 0 treffers).

## Fase 3 (Lab 7, SAM 2.1)
- YOLOE("fish") -> box -> SAM geeft op alle 5 foto's een strak visvormig masker (35k-84k px). Schubben en vinnen blijven goed behouden.
- Eén SAM-call kost ~2-5 s op CPU (afbeelding wordt elke keer opnieuw ge-embed). Caching van de image-embedding zou klikken veel sneller maken.
- Meerdere punten voor één object moeten genest meegegeven worden (points=[[p1,p2]]), anders worden het losse objecten.
- Zwakke plekken: dunne lijntjes (vislijn/haak) komen soms mee in het masker.

## Fase 5 (Lab 8, matching)
- Controle met een gedraaide/geschaalde/verdonkerde kopie van img04: ORB 805/821 inliers, SIFT 608/629, ALIKED+LightGlue 907/907.
- Twee verschillende vissen (img01-05 onderling): 4-10 inliers. Bij een homografie zijn 4 inliers altijd triviaal (4 punten passen altijd), dus pas boven ~15-20 is het betekenisvol.
- Dit verschil (honderden vs. <10) is de basis van re-ID. ALIKED+LightGlue is neuraal en kost ~1 s per paar op CPU; SIFT ~0.1 s.

## Lab 8 verbeterd voor lastige paren (vis 600 / 618)
Meting met `scripts/eval_matching.py` (5 paren zelfde vis, 4 paren andere vis; inliers).
Probleem: vis 618 plank~vangst (donker/glanzend vs. overbelicht, ander camera) gaf 0-4 inliers.
Oorzaken: contour-keypoints op de uitsnederand, resolutie 1024 (5115 px foto -> detail weg), licht/kleurverschil, weinig textuur (spiegelkarper).
Resultaten ALIKED+LightGlue (homografie), zelfde vis min / andere vis max inliers:
- basis (1024, geen masker): zelfde 4-53, anders 4-8
- + masker + CLAHE (1024): zelfde 13-113, anders 4-23
- + masker + CLAHE + 1536 px (nieuwe default): zelfde 23-203, anders 5-24  (618 plank~vangst2: 4 -> 29)
- affine i.p.v. homografie: zelfde 20-99, anders 3-18 (schoner op negatieven, lager op positieven)
SIFT blijft zwak (<=32 inliers voor alle paren), ook met 2048 px + CLAHE.
Let op: de scheiding is niet perfect (laagste zelfde-vis 23 vs. hoogste andere-vis 24). Een harde drempel op inliers volstaat niet; embeddings (Lab 9) als shortlist + dit als re-ranker blijft nodig.

## Bulk-uitsneden (602-613)
- `scripts/make_cutouts.py`: YOLOE ("carp","fish") -> hoogste box -> SAM 2.1 base -> grootste samenhangende deel -> PNG met alfa, bijgesneden op de vis. ~4-5 s per foto op CPU, ook voor 5184x3456-foto's.
- 15 foto's verwerkt (6 plank, 9 vangst); aanwezig waren alleen 602, 604, 606, 607, 609, 613.

## Fase 6 (Lab 9, embeddings)
Meting plank-uitsnede -> vangst-uitsneden (8 vissen, 1 kans op 8 = toeval), top-1 juiste vis:
- DINOv2-small 2/8, DINOv2-base 2/8, CLIP-B/32 1/8, MegaDescriptor-S-224 2/8, MegaDescriptor-L-384 3/8.
- Matching (Lab 8, ALIKED+LightGlue, inliers) haalt 7/8. Globale embeddings zijn hier dus veel zwakker dan lokale features.
- vangst->vangst (zelfde vis, 2e foto, 20 kandidaten): top-1 slechts 0-3 van 10 (toeval = 0,5).
- Sanity-check: een gedraaide/verkleinde kopie van dezelfde foto scoort 0,83 (MegaDesc-S) / 0,96 (DINOv2-base) -> pijplijn werkt.
- Verklaring: embeddings coderen vooral de foto-omstandigheden. MegaDesc-S: plank604~plank607 (andere vis, zelfde donkere foto-stijl) 0,63 vs plank604~vangst604 (zelfde vis, bleke foto) 0,29.
- Grijs of CLAHE vóór het embedden helpt niet consistent (DINOv2-base grijs 4/8, MegaDesc slechter of gelijk).
- Gevolg voor Lab 10: embeddings alleen als grove shortlist is riskant; lokale matching (inliers) moet het werk doen, eventueel met een fine-tune van een embedding op eigen visdata.

## Fase 7 (Lab 10, mini re-ID)
Galerij = 13 vangst-uitsneden (8 vissen); queries = 8 plank-uitsneden (leave-one-out niet nodig: planks zitten niet in de galerij). Oordeel-drempel 20 inliers.
- Zonder shortlist (alles met LightGlue): top-1 7/8, top-5 7/8. Enige fout: vis 606 (6 inliers eigen vs. 16 beste andere) -> oordeel "nieuw" (fout, hoort "bekend").
- Shortlist DINOv2-base (6 foto's): top-1 6/8. Shortlist MegaDescriptor-L-384 (6): top-1 6/8. Embedding-shortlists kosten dus juist een goede treffer; bij zo'n kleine galerij is een shortlist onnodig.
- Een niet-bijbehorende vis (img04, uit de oude testfoto's) geeft max 4 inliers -> "nieuw individu" (juist).
- Tijd: ~5 s per query (13 paren) met warme feature-cache; ~45 s koud (ALIKED op 1536 px per nieuwe foto). Uitsnijden van een originele foto: ~20 s (inclusief laden van YOLOE+SAM).
- Drempel 20 scheidt hier 7/8 goede van de fouten, maar de marge is klein (laagste goede 24, hoogste foute 40 bij andere paren in Lab 8). Meer vissen en foto's nodig om een drempel te kalibreren.


## Richting en mappen (plank = bron, vangst = query)

Domeinkennis: de **plankfoto** is de bronfoto (de jonge vis, eerste foto voor het uitzetten in het water). **Vangstfoto's** kunnen jaren later zijn: de vis is gegroeid, kan beschadigd zijn of schubben kwijt zijn. Het doel is daarom: **van een vangstfoto de plankfoto (= het individu) vinden.**

- **Mappen:** `data/images/plank/` (bronfoto-uitsneden), `data/images/vangst/` (vangst-uitsneden), originelen in `data/images/JK Karpers/`. Mappen die met `_` beginnen (bv. `_oud`) worden genegeerd.
- **Image-id = pad relatief aan `data/images`**, bv. `vangst/uitsnede_vangst-600.oni(2).png`. De rol (plank/vangst) komt uit de map, of anders uit het voorvoegsel van de bestandsnaam (`backend/labs/paths.py`). Het visnummer is het eerste getal van 3 cijfers in de bestandsnaam.
- **Lab 10:** query = vangstfoto; galerij = plankfoto's per individu. Bevestigde vangsten kunnen als extra tijdpunt in de galerij (vinkje "Ook bevestigde vangsten als tijdpunt gebruiken"), standaard doen alleen plankfoto's mee.
- **Lab 9 en `scripts/eval_matrix.py`:** meettabellen zijn omgedraaid (vangst-uitsneden als query tegen plank-uitsneden).
- **Uitsnijden:** `scripts/make_cutouts.py "plank_6*" "vangst_6*"` zoekt recursief en schrijft naar `plank/` of `vangst/`; uploaden kan met een rolkeuze.
- **Migratie van caches:** oude sleutels (kale bestandsnaam) in embedding-caches, flanks en galerij worden bij het laden herleid naar het pad-id. De oude automatisch gevulde galerij (vangsten) is bewaard als `data/cache/reid_gallery.old.json`.
- **Open vraag:** hoeveel tijd zit er tussen plank en vangst? Een mogelijke vervolgstap is een tijdmeting (score tegen jaren tussen de foto's) en een schub-constellatie als kenmerk dat langzaam verandert.

## Lab 11 (experiment): rij rugschubben als reeks — resultaat: nog niet bruikbaar

- **Waarom:** bij vis 618 (plank vs vangst 2) liggen 37 van de 48 matches op de kop en nauwelijks op de rug. De rij schubben is wel zichtbaar dezelfde, maar klein, onderling gelijkend, en donker/glanzend (plank) tegen bleek/overbelicht (vangst). Zonder CLAHE 0 matches; masker aan/uit, 2048 px, SIFT/ORB of alleen de rugzone matchen helpt niet (`scripts/verdeling.py`).
- **Opgeruimd:** de experimentcode (`scales.py`, `scales_probe.py`, `scales_matrix.py`) en de tussenafbeeldingen zijn verwijderd; hieronder staat wat erin zat en wat eruit kwam. `scripts/verdeling.py` (waar liggen keypoints en matches per lichaamszone) is blijven staan.
- **Idee:** de rugrand afrollen tot een rechte strook (`unroll`), de schubbenketen vinden (blob-respons + dynamisch programmeren) en de reeksen (positie langs het lichaam) uitlijnen (1D-uitlijning `match_chains`).
- **Haalbaarheid:** de strook laat de keten bij de meeste foto's goed zien (afbeelding per foto), maar de detectie is onbetrouwbaar (9-27 pieken per foto, terwijl er ongeveer 18-22 schubben zijn; padafwijkingen bij kop, vin en opstaande rugvin).
- **Meting** (13 vangsten tegen 8 planken): top-1 slechts 1-4 van 13 (kans: ~1,6). De score volgt het aantal gevonden pieken: een bijna-periodieke reeks past op elke andere reeks. Genormaliseerde scores (Jaccard, meetkundig) en tolerantie 0,004-0,008 geven geen betere uitkomst.
- **Conclusie:** met alleen posities van pieken is dit niet onderscheidend. Eerst betere schubdetectie (individuele schubmaskers, grootte en vorm per schub, aantal en afwijkingen in de reeks) en meer informatie per schub nodig. Niet in de UI gezet.

## Correctie van de meting: gelijkspel telt niet meer in het voordeel van de juiste vis

- **Fout:** bij evenveel inliers (vaak 0 tegen 0) kreeg de juiste vis rang 1, omdat alleen *strikt hogere* scores telden. Dat maakte de eerste versie van `scripts/eval_prefilter.py` onbruikbaar (schijnbaar ~100% terwijl 37 van 40 juiste planken score 0 hadden).
- **Rechtgezet:** `scripts/eval_matrix.py`, `reid.evaluate` en `eval_prefilter.py` rekenen nu pessimistisch: rang = 1 + aantal andere vissen met een score >= de juiste.
- **Eerdere tabellen opnieuw nagerekend** (alleen top-1 kan veranderen): alle hoofdmetingen (hele vis, resolutie 1024/768/512, zones als bonus, Lab 10 vangst -> plank 9 van 13) blijven gelijk. Veranderd: "alleen zones, score 0,5" 6 -> 5 van 8 (gelijkspel bij 618: 0 tegen 0) en "resolutie 384 px" 5 -> 4 van 8 (gelijkspel bij 602: 6 tegen 6). De conclusies (hele vis beter dan alleen zones; kleinere resolutie helpt niet) worden daardoor sterker, niet zwakker.
- **Embedding-shortlist (Lab 9):** cosinuswaarden zijn continu, dus geen gelijkspel; die cijfers (recall@20 28-36%) staan.

## Versnellen op de processor (Intel Core Ultra 7 258V, Arc 140V, NPU)

- **Gemeten** (`scripts/profile_cpu.py`, 8 vissen, 2048 keypoints): features 1,4-1,9 s per foto, match 0,43-0,46 s per paar (warm). De eerdere schatting van 2 s per paar was fout (kwam uit koude features). Een volledige query tegen 156 plankfoto's kost ~65-80 s.
- **Minder keypoints of LightGlue vroeg stoppen** maakt sneller (0,17-0,27 s per paar) maar verliest 2-3 van 13 vissen in top-1: geen gratis winst.
- **Aantal threads** (3-8) geeft geen duidelijke winst (verschil <10% en onregelmatig); standaard ongewijzigd. Een eerdere indruk dat 4 threads sneller was bleek ruis.
- **Gedaan:** features gaan nu ook naar schijf (`data/cache/features/`, 156 planken = 104 MB; sleutel = pad, mtime, grootte, instellingen), dus na een herstart hoeven ze niet opnieuw (156 x 1,8 s = ~4,7 min). Knop "Features voorberekenen" in Lab 10 en voortgangsregel bij een zoekactie (`/api/reid/progress`). Zones als extra bewijs staan nu standaard uit (3x trager).
- **Niet gedaan:** Intel-GPU (PyTorch XPU, aparte omgeving, grote download, onzeker voor ALIKED's deformable convolution) en OpenVINO/NPU (alleen voor YOLO relevant). Pas zinvol als meer snelheid echt nodig is.
- **Nauwkeurigheid met 156 kandidaten:** vangst 600 (2) vindt plank 600 als eerste, maar met maar 9 inliers tegen 7 voor de beste foute: de marge krimpt zodra er meer kandidaten zijn (het maximum over meer foute planken stijgt). De drempel "bekend" (12) past daar niet meer bij.

## Flank-labels verwijderd

- Alle foto's zijn met de kop naar links genomen (linkerflank), dus het instellen en filteren op flank (L/R) is overbodig en weggehaald: paneel en vinkje in Lab 10, `/api/flank(s)`, `flank_filter` in query/evaluate en de schema's, en `data/cache/flanks.json`.
- De richting van kop/staart voor de lichaamsas (zones, positie-eis) komt los daarvan uit de maskervorm (`matching._body_axis`) en blijft werken.

## Datumfilter in Lab 10 (altijd aan)

- **Regel:** een plankfoto is de eerste foto vóór het uitzetten, dus een plankfoto van NA de vangstdatum kan niet bij die vangst horen. Zulke plankfoto's worden overgeslagen als beide datums (EXIF van de originele foto) bekend zijn, op dagniveau. Niet instelbaar; bij een onbekende vangstdatum geen filter. Het aantal overgeslagen foto's staat in stap 2 van het debug-paneel.
- **Effect:** gemiddeld valt 40 van de 156 plankfoto's af per vangst met datum (min 0, max 127), dus ~26% minder rekentijd; bij vangst 401 (2) waren het er 12 (de onmogelijke nummer 1, vis 713 met plank uit 2014, verdween).
- **Risico (gemeten):** van 232 juiste paren met beide datums is er 1 dat het filter ten onrechte zou uitsluiten: vis 101 (plank 26-11-2005, vangst 21-05-2005, een half jaar eerder). Waarschijnlijk een verkeerde camerakloek of de bronfoto is niet de eerste. Eventueel de datum controleren.
