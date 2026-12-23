# VibeVoice Studio

Offline speech-to-text for Windows with speaker labels. Files or live
microphone in, text and subtitles out. Everything runs on your own NVIDIA card.

[Magyar leírás](README_HU.md) · [Changes](CHANGELOG.md)

## What it does

- Transcribes audio and video files, one by one or as a queue
- Live transcription from the microphone; the recording is kept in
  `Music\VibeVoice Studio`
- Tells speakers apart; they can be renamed or joined
- Word-level times
- Saves Word, text, subtitle (SRT, VTT), CSV, Markdown and JSON files
- Searchable history

## Requirements

- Windows 10 or 11, Python 3.11 or 3.12
- NVIDIA graphics card (there is no CPU mode); developed on an RTX 5070, 12 GB
- About 15 GB of free disk space for the packages and models
- FFmpeg for video files

## Start

Double-click `run.bat`. The first start creates a Python environment in `venv`
and installs the packages; later starts only check that nothing is missing.
The first transcription downloads the speech model;
you can also do it in **Settings**.

### Speaker labels

Pyannote needs a free Hugging Face token: accept the terms of
[speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), then
paste the token in Settings, under **Speaker recognition**, and press **Check**. Without it the app still
transcribes, says so, and puts everything under one speaker.

## Speech model

Recognition is done by NVIDIA's [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2)
(3.9 GB, CC BY 4.0, commercial use allowed). Of the models measured here it made
the fewest errors on live Hungarian speech.

It knows 25 European languages: Bulgarian, Croatian, Czech, Danish, Dutch,
English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian,
Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian,
Spanish, Swedish and Ukrainian. It assumes one language per recording, and can
translate to English.

## How it works

`Audio -> Silero VAD -> speech recognition -> Pyannote speakers -> export`

- `src/vibevoice/pipeline` - the stages and their order
- `src/vibevoice/asr/engines/canary` - the speech engine
- `src/vibevoice/ui` - PySide6 interface
- `src/vibevoice/store` - settings and history (`%APPDATA%\VibeVoiceStudio`)

## Development

```powershell
venv\Scripts\python -m pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
```

`installer/vibevoice.iss` is not usable at the moment: it never installs its
own Python. See [the audit](docs/AUDIT_2026-12.md).
