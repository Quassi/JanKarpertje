# JanKarpertje op je laptop zetten

JanKarpertje is een programma dat op je eigen laptop draait en in je browser werkt. Je geeft het een **vangstfoto** van een
spiegelkarper, en het zoekt de bijbehorende **plankfoto** (de eerste foto van die vis, vóór het uitzetten). Het is een experiment:
het heeft het niet altijd goed, dus controleer de uitslag altijd zelf.

Volg de stappen van boven naar beneden. Alles wat in een grijs blok staat, kopieer je regel voor regel en druk je op Enter.

## Wat je nodig hebt
- Een laptop met **Windows 10 of 11**
- Minstens **5 GB vrije schijfruimte**; 8 GB werkgeheugen of meer is aan te raden
- Internet (de eerste keer wordt ruim 1 GB gedownload; ook daarna is internet nodig voor de opmaak van de pagina)

**VS Code?** Aan te raden, niet verplicht. Je hebt er de bestanden en de opdrachtregel in één venster.

## Stap 1. Drie programma's installeren (eenmalig)
Klik op Start, typ `PowerShell` en open **Windows PowerShell**. Voer uit:

```powershell
winget install -e --id Python.Python.3.13
winget install -e --id Git.Git
winget install -e --id Microsoft.VisualStudioCode
```

Zeg ja als er om toestemming wordt gevraagd. **Sluit PowerShell daarna en open het opnieuw.** Controleer:

```powershell
py -3.13 --version
git --version
```

Zie je twee keer een versienummer, dan ben je klaar voor stap 2.

## Stap 2. Het programma ophalen (eenmalig)
Zet het niet in Documenten of OneDrive: dan gaat OneDrive duizenden bestanden synchroniseren.

```powershell
mkdir C:\Projecten
cd C:\Projecten
git clone https://github.com/Quassi/JanKarpertje.git
cd JanKarpertje
code .
```

VS Code opent nu de map. Vraagt het of je de makers vertrouwt, kies dan ja. Open onderin een opdrachtregel via het menu
**Terminal > New Terminal**. Alle volgende opdrachten typ je daar.

## Stap 3. Installeren (eenmalig)
Voer de regels **een voor een** uit en wacht steeds tot de vorige klaar is.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install "git+https://github.com/ultralytics/CLIP.git"
.\.venv\Scripts\python.exe -I scripts\download_models.py
```

De laatste opdracht haalt de modellen op (ongeveer 0,5 GB). Typ `j` en Enter als daarom wordt gevraagd.
Gele waarschuwingen (`Warning`) kun je negeren.

## Stap 4. Starten

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app
```

Wacht tot er `Uvicorn running on http://127.0.0.1:8000` staat en open dan in je browser: **http://localhost:8000**

Laat dit venster open zolang je het programma gebruikt. Stoppen doe je met `Ctrl+C`.

## Stap 5. Je foto's erin zetten
Het programma is eerst **leeg**: er zitten geen foto's bij. De mappen staan al klaar onder `C:\Projecten\JanKarpertje`.
Zet je foto's hierin (in elke map staat een tekstbestandje met de naam ervan):

```
data\images\origineel\Karper\plank      de eerste foto van elke vis
data\images\origineel\Karper\Vangst     latere vangstfoto's
```

**Namen:** begin de naam met het visnummer van 2 of 3 cijfers. Bijvoorbeeld `600.oni.JPG` (plank) en `600.oni(2).JPG`,
`600.oni(3).JPG` (vangsten van dezelfde vis).

**Gebruik de originele foto's**, via een USB-stick of een downloadlink. Via WhatsApp verdwijnt de opnamedatum, en die gebruikt
het programma om onmogelijke vissen over te slaan.

**Foto's klaarmaken:** het programma knipt elke vis uit zijn achtergrond. Open een **tweede** terminal
(**Terminal > New Terminal**) en voer uit:

```powershell
.\.venv\Scripts\python.exe -I scripts\make_cutouts.py
```

Reken op ongeveer 5 seconden per foto, op een oudere laptop meer. Heb je later nieuwe foto's, voer dan dezelfde opdracht
weer uit: wat al klaar is, wordt overgeslagen.

## Stap 6. Een vis zoeken
1. Ververs de pagina in de browser (`F5`). Links zie je twee lijsten: **Plank** en **Vangst**.
2. Klik boven op het tabblad **Lab 10**.
3. Klik op **Vul met plankfoto's (bron)**. Doe dit ook na het toevoegen van nieuwe plankfoto's.
4. Klik op **Features voorberekenen** en wacht tot het klaar is (een paar minuten bij ruim 150 foto's).
5. Kies links een **vangstfoto** en klik op **Zoek kandidaten**. Bij ongeveer 150 plankfoto's duurt dat 1 tot enkele minuten.
6. Je ziet de vijf meest waarschijnlijke vissen. Klik er een aan om te zien welke punten overeenkomen, en oordeel zelf.

De andere tabbladen (Lab 1 tot 9) laten zien hoe beeldherkenning werkt. Sommige halen bij het eerste gebruik zelf nog een model op.

## Een volgende keer
Open VS Code met de map `C:\Projecten\JanKarpertje`, open een terminal en voer alleen stap 4 uit.
Een nieuwe versie van het programma ophalen:

```powershell
git pull
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Als iets niet werkt
| Probleem | Oplossing |
|---|---|
| `py`, `git` of `winget` wordt niet herkend | Sluit PowerShell of VS Code en open opnieuw. Ontbreekt `winget`, installeer dan "App Installer" uit de Microsoft Store |
| Poort 8000 is al in gebruik, of de pagina geeft 404 | Start met `... backend.main:app --port 8001` en open http://localhost:8001 |
| De pagina ziet er kaal uit | Controleer je internetverbinding en ververs |
| Een download mislukt | Voer dezelfde opdracht nog eens uit; wat al binnen is wordt niet opnieuw gehaald |
| Geen foto's in de lijsten | Controleer de mapnamen en of je `make_cutouts.py` hebt uitgevoerd, en ververs |

Gebruik het programma **alleen op je eigen laptop**: er zit geen wachtwoord op.
