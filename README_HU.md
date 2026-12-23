# VibeVoice Studio

<p align="center">
  <img src="assets/logo.png" alt="VibeVoice Studio" width="120"/>
</p>

Internet nélkül működő beszédfelismerő Windowsra, beszélők szerinti bontással.
Fájlból vagy élő mikrofonból készít szöveget és feliratot. Minden a saját
gépeden fut, semmit nem küld el.

![Kész leirat három beszélővel](docs/screenshots/files.png)

[🇬🇧 English](README.md) ·
[Letöltés](../../releases) ·
[Változások](CHANGELOG.md) ·
[**☕ Támogatás**](#support)

<table align="center">
<tr><td align="center">

<h3>☕ Tetszik a VibeVoice Studio?</h3>

Ha hasznosnak találod a projektet és szeretnéd támogatni a munkámat, meghívhatsz egy kávéra!

<a href="https://revolut.me/hojsz?currency=EUR&amp;amount=500&amp;note=5eur"><img src="https://img.shields.io/badge/Megh%C3%ADvlak%20egy%20k%C3%A1v%C3%A9ra%20%285%20%E2%82%AC%29-0666EB?style=for-the-badge&amp;logo=revolut&amp;logoColor=white" alt="Revolut" height="42"/></a>
&nbsp;
<a href="https://ko-fi.com/thomashoysgameaudio"><img src="https://img.shields.io/badge/T%C3%A1mogat%C3%A1s%20Ko--fi--n-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Ko-fi" height="42"/></a>

<sub>A Revolut 5 €-val előre kitöltve nyílik meg, az összeg átírható. Revolut-fiók nem kell hozzá: bankkártya, Apple Pay vagy Google Pay is jó.</sub>

</td></tr>
</table>

---

## Mit tud?

- Hang- és videófájlok leiratozása egyenként vagy sorban
- Élő leiratozás mikrofonról; a felvétel a `Zene\VibeVoice Studio` mappába kerül
- Beszélők megkülönböztetése; a nevük átírható, két bejegyzés összevonható
- Szavankénti időzítés
- Mentés Word, szöveg, felirat (SRT, VTT), CSV, Markdown és JSON formátumba
- Kereshető előzmények

![A Live oldal](docs/screenshots/live.png)

## Telepítés

Töltsd le a `VibeVoiceStudio_2.0.0_Setup.exe` fájlt a
[kiadások](../../releases) közül, és indítsd el. Minden benne van, a modellek
is: nem kell Python, letöltés vagy regisztráció, és rendszergazdai jogot sem kér.

- 64 bites Windows 10 (1903 vagy újabb) vagy 11
- 2,3 GB szabad hely
- DirectX 12-es videokártya. NVIDIA RTX 5070-en készült: egy 100 perces felvétel
  2 percnél rövidebb idő alatt kész. AMD és Intel kártyán is mennie kell, de ezt
  még nem próbáltuk. Kártya nélkül a processzor dolgozik; ugyanezen a gépen ez
  nagyjából annyi ideig tart, mint maga a felvétel.

A telepítő nincs aláírva, ezért a Windows ismeretlen kiadóra figyelmeztethet.
Eltávolításkor a leiratok és a beállítások megmaradnak (`%APPDATA%\VibeVoiceStudio`).

## Beszédmodell

A felismerést az NVIDIA [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2)
modellje végzi (CC BY 4.0 licenc, kereskedelmi célra is használható), ONNX
formátumban, fél pontossággal (1,9 GB). Az
itt kimért modellek közül ez hibázott a legkevesebbet élő magyar beszéden.

25 európai nyelvet ismer: angol, bolgár, cseh, dán, észt, finn, francia, görög,
holland, horvát, lengyel, lett, litván, magyar, máltai, német, olasz, orosz,
portugál, román, spanyol, svéd, szlovák, szlovén, ukrán. Egy felvételen belül
egyetlen nyelvvel számol. Angolra fordítani is tud.

## Fejlesztés

Python 3.11 kell hozzá, és a `vibevoice-models` mappa a projektben (egy telepített
példányból, vagy a `tools/convert_models.py` készíti el):

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
venv\Scripts\python -m pytest
.\run.bat
venv\Scripts\python tools\build.py --setup
```

Az utolsó parancs elkészíti az exét és a telepítőt, és közben minden lépést
kipróbál. Visual Studio 2022 (C++) és Inno Setup kell hozzá.

## Licenc

A VibeVoice Studio kódja [MIT-licenc](LICENSE) alatt áll: bárki használhatja,
módosíthatja és továbbadhatja, üzletileg is, ha a szerzői jogi sor vele marad.

A beszédmodellek és a programkönyvtárak mások munkái, és a saját licencük
érvényes rájuk:

| Modell | Készítő | Licenc |
|---|---|---|
| Canary 1B v2 | NVIDIA | CC BY 4.0 |
| WeSpeaker ResNet34-LM | WeSpeaker | CC BY 4.0 |
| segmentation-3.0 | pyannote | MIT |
| Silero VAD | Silero Team | MIT |

Linkek, módosítások és a többi összetevő: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

---

<a id="support"></a>
## ☕ Támogatás

<table align="center">
<tr><td align="center">

<h3>☕ Tetszik a VibeVoice Studio?</h3>

Ha hasznosnak találod a projektet és szeretnéd támogatni a munkámat, meghívhatsz egy kávéra!

<a href="https://revolut.me/hojsz?currency=EUR&amp;amount=500&amp;note=5eur"><img src="https://img.shields.io/badge/Megh%C3%ADvlak%20egy%20k%C3%A1v%C3%A9ra%20%285%20%E2%82%AC%29-0666EB?style=for-the-badge&amp;logo=revolut&amp;logoColor=white" alt="Revolut" height="42"/></a>
&nbsp;
<a href="https://ko-fi.com/thomashoysgameaudio"><img src="https://img.shields.io/badge/T%C3%A1mogat%C3%A1s%20Ko--fi--n-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Ko-fi" height="42"/></a>

<sub>A Revolut 5 €-val előre kitöltve nyílik meg, az összeg átírható. Revolut-fiók nem kell hozzá: bankkártya, Apple Pay vagy Google Pay is jó.</sub>

</td></tr>
</table>
