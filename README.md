# VibeVoice Studio

Offline speech-to-text for Windows with speaker labels. Files or live
microphone in, text and subtitles out. Everything runs on your own computer, and
nothing is sent anywhere.

[Magyar leírás](README_HU.md) · [Changes](CHANGELOG.md)

## What it does

- Transcribes audio and video files, one by one or as a queue
- Live transcription from the microphone; the recording is kept in
  `Music\VibeVoice Studio`
- Tells speakers apart; they can be renamed or joined
- Word-level times
- Saves Word, text, subtitle (SRT, VTT), CSV, Markdown and JSON files
- Searchable history

## Install

Run `VibeVoiceStudio_2.0.0_Setup.exe`. It has everything inside, the models too:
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

Components made by others: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
