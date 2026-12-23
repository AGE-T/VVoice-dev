# VibeVoice Studio

Internet nélkül működő beszédfelismerő Windowsra, beszélők szerinti bontással.
Fájlból vagy élő mikrofonból készít szöveget és feliratot, a saját NVIDIA
kártyádon.

[English](README.md) · [Változások](CHANGELOG.md)

## Mit tud?

- Hang- és videófájlok leiratozása egyenként vagy sorban
- Élő leiratozás mikrofonról; a felvétel a `Zene\VibeVoice Studio` mappába kerül
- Beszélők megkülönböztetése (Speaker 1, Speaker 2, ...)
- Szavankénti időzítés
- Mentés TXT, SRT, VTT, JSON, CSV, Markdown és DOCX formátumba
- Kereshető előzmények

## Mi kell hozzá?

- Windows 10 vagy 11, Python 3.11 vagy 3.12
- NVIDIA videokártya (processzoron nem fut); RTX 5070-en, 12 GB-tal készült
- Kb. 15 GB szabad hely a csomagoknak és a modelleknek
- Videókhoz FFmpeg

## Indítás

Kattints duplán a `run.bat` fájlra. Az első indítás létrehozza a `venv` mappát
és telepíti a csomagokat, a későbbiek már csak a hiányzókat keresik. A
beszédmodellt a **Downloads** oldalon lehet letölteni.

### Beszélők felismerése

A Pyannote-hoz ingyenes Hugging Face token kell: fogadd el a
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
és a [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
feltételeit, majd illeszd be a tokent a Settings oldalon, és nyomd meg a
**Test Token** gombot. Token nélkül is van leirat, de minden egyetlen beszélő
alá kerül, és ezt a program jelzi.

## Beszédmodell

A felismerést az NVIDIA [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2)
modellje végzi (3,9 GB, CC BY 4.0 licenc, kereskedelmi célra is használható). Az
itt kimért modellek közül ez hibázott a legkevesebbet élő magyar beszéden.

25 európai nyelvet ismer: angol, bolgár, cseh, dán, észt, finn, francia, görög,
holland, horvát, lengyel, lett, litván, magyar, máltai, német, olasz, orosz,
portugál, román, spanyol, svéd, szlovák, szlovén, ukrán. Egy felvételen belül
egyetlen nyelvvel számol. Angolra fordítani is tud.

## Fejlesztés

```powershell
venv\Scripts\python -m pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
```

Az `installer/vibevoice.iss` telepítő jelenleg nem használható, lásd
[az átvizsgálást](docs/AUDIT_2026-12.md).
