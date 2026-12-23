# VibeVoice Studio

<p align="center">
  <img src="assets/logo.png" alt="VibeVoice Studio" width="120"/>
</p>

Offline speech-to-text for Windows with speaker labels. Files or live
microphone in, text and subtitles out. Everything runs on your own computer, and
nothing is sent anywhere.

![A finished transcript with three speakers](docs/screenshots/files.png)

[🇭🇺 Magyar leírás](README_HU.md) ·
[Download](../../releases) ·
[Changes](CHANGELOG.md) ·
[**☕ Support**](#support)

<table align="center">
<tr><td align="center">

<h3>☕ Do you like VibeVoice Studio?</h3>

If you find this project helpful and want to support my work, feel free to buy me a coffee!

<a href="https://revolut.me/hojsz?currency=EUR&amp;amount=500&amp;note=5eur"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee%20%285%20%E2%82%AC%29-0666EB?style=for-the-badge&amp;logo=revolut&amp;logoColor=white" alt="Revolut" height="42"/></a>
&nbsp;
<a href="https://ko-fi.com/thomashoysgameaudio"><img src="https://img.shields.io/badge/Support%20me%20on%20Ko--fi-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Ko-fi" height="42"/></a>

<sub>Revolut opens with 5 € filled in and you can change the amount. No Revolut account needed: a bank card, Apple Pay or Google Pay works too.</sub>

</td></tr>
</table>

---

## What it does

- Transcribes audio and video files, one by one or as a queue
- Live transcription from the microphone; the recording is kept in
  `Music\VibeVoice Studio`
- Tells speakers apart; they can be renamed or joined
- Word-level times
- Saves Word, text, subtitle (SRT, VTT), CSV, Markdown and JSON files
- Searchable history

![The Live page](docs/screenshots/live.png)

## Install

Download `VibeVoiceStudio_2.0.0_Setup.exe` from the
[releases](../../releases) and run it. It has everything inside, the models too:
no Python, no download, no account. It does not ask for administrator rights.

- Windows 10 (1903 or newer) or 11, 64-bit
- 2.3 GB of disk space
- A graphics card with DirectX 12. Developed and measured on an NVIDIA RTX 5070:
  a 100-minute recording takes under 2 minutes. AMD and Intel cards should work
  but have not been tried. Without a card the processor does the work; on the same
  computer that takes about as long as the recording.

The installer is not signed, so Windows may warn about an unknown publisher.
Uninstalling keeps your transcripts and settings (`%APPDATA%\VibeVoiceStudio`).

## Speech model

Recognition is done by NVIDIA's [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2)
(CC BY 4.0, commercial use allowed),
converted to ONNX in half precision (1.9 GB). Of the models measured here it made
the fewest errors on live Hungarian speech.

It knows 25 European languages: Bulgarian, Croatian, Czech, Danish, Dutch,
English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian,
Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian,
Spanish, Swedish and Ukrainian. It assumes one language per recording, and can
translate to English.

## How it works

`Audio -> Silero VAD -> Canary -> pyannote speakers -> export`, all in ONNX Runtime
with DirectML. There is no PyTorch.

- `src/vibevoice/native` - the models
- `src/vibevoice/pipeline` - the stages and their order
- `src/vibevoice/asr/engines/canary` - languages, repeats, word times
- `src/vibevoice/ui` - PySide6 interface
- `src/vibevoice/store` - settings and history
- `tools/launcher` - `VibeVoice Studio.exe`: a small C program with Python inside

## Development

With Python 3.11, and `vibevoice-models` in the project folder (from an
installed copy, or made by `tools/convert_models.py`):

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
venv\Scripts\python -m pytest
.\run.bat
venv\Scripts\python tools\build.py --setup
```

The last one builds `build\VibeVoice Studio\VibeVoice Studio.exe`, tries every
step with it, and makes the installer. It needs Visual Studio 2022 (C++) and Inno
Setup.

## License

The code of VibeVoice Studio is under the [MIT License](LICENSE): anyone may use,
change and share it, also commercially, if the copyright notice stays with it.

The speech models and libraries are the work of others and keep their own
licences:

| Model | By | Licence |
|---|---|---|
| Canary 1B v2 | NVIDIA | CC BY 4.0 |
| WeSpeaker ResNet34-LM | WeSpeaker | CC BY 4.0 |
| segmentation-3.0 | pyannote | MIT |
| Silero VAD | Silero Team | MIT |

Links, changes and all the other components: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

---

<a id="support"></a>
## ☕ Support

<table align="center">
<tr><td align="center">

<h3>☕ Do you like VibeVoice Studio?</h3>

If you find this project helpful and want to support my work, feel free to buy me a coffee!

<a href="https://revolut.me/hojsz?currency=EUR&amp;amount=500&amp;note=5eur"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee%20%285%20%E2%82%AC%29-0666EB?style=for-the-badge&amp;logo=revolut&amp;logoColor=white" alt="Revolut" height="42"/></a>
&nbsp;
<a href="https://ko-fi.com/thomashoysgameaudio"><img src="https://img.shields.io/badge/Support%20me%20on%20Ko--fi-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Ko-fi" height="42"/></a>

<sub>Revolut opens with 5 € filled in and you can change the amount. No Revolut account needed: a bank card, Apple Pay or Google Pay works too.</sub>

</td></tr>
</table>
