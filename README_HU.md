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

## Beszédmodellek

| Motor | Modell | Mire jó? | Licenc |
|---|---|---|---|
| Faster-Whisper | Whisper Large V3 Turbo | Gyors, mindennapi használat | MIT |
| CrisperWhisper | CrisperWhisper 2.0 | Szó szerinti szöveg, töltelékszavakkal | Csak nem kereskedelmi kutatásra, a leirat is |

## Fejlesztés

```powershell
venv\Scripts\python -m pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
```

Az `installer/vibevoice.iss` telepítő jelenleg nem használható, lásd
[az átvizsgálást](docs/AUDIT_2026-12.md).
