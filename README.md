# VibeVoice Studio - Pipeline-Based Offline Speech Studio

A professional, native Windows 11 desktop application for fully offline speech
processing. Built with Python 3.12+, PySide6 (Qt6), PyTorch, and CUDA.

**Repository:** https://github.com/AGE-T/VVoice-dev

---

## What Is VibeVoice Studio?

VibeVoice Studio is a **pipeline-based speech studio** - not just an ASR tool.
Every transcription runs through a 5-stage pipeline where each stage is a
swappable engine with a common interface:

```
Audio -> [VAD] -> [ASR] -> [Alignment] -> [Speaker] -> [Export]
         Silero   Whisper   wav2vec2      Pyannote     TXT/SRT/
                  / MOSS    (Hungarian)   3.1          JSON/...
```

The user chooses a **transcription mode** that defines exactly which engines
run - no confusion about what's happening under the hood.

---

## Features

- **Pipeline architecture** - 5 independent stages (VAD, ASR, Alignment,
  Speaker, Export), each with a swappable engine
- **3 transcription modes** - the user always knows which engines will run
- **Speaker diarization** - real speaker labels via Pyannote 3.1
  (Speaker 1, Speaker 2, ...) - not just "Speaker 1" for everything
- **Word-level alignment** - wav2vec2 Hungarian refines timestamps
- **Live microphone mode** - real-time transcription from your microphone
- **Batch processing** - queue multiple files, process sequentially
- **Multi-format export** - TXT, SRT, JSON, VTT, CSV, Markdown, DOCX
- **FFmpeg integration** - audio extraction from video files (MP4, MOV, MKV)
- **10-page sidebar UI** - Home, Transcription, Live, Models, Downloads,
  Export, History, Settings, Diagnostics, About
- **Offline inference** - no internet required after model download
- **NVIDIA GPU acceleration** - automatic cu128/cu121 detection for RTX 50-series
- **No CPU fallback** - models run on GPU or the app fails with a clear error
- **No manual installation** - `run.bat` auto-installs all dependencies

---

## Transcription Modes

The Transcription page shows 3 mode cards. Each mode defines exactly which
engines run:

| Mode | VAD | ASR | Alignment | Speaker | HF Token? | Use Case |
|------|-----|-----|-----------|---------|-----------|----------|
| **Whisper + Diarization** | Silero | Whisper Turbo | wav2vec2 HU | Pyannote 3.1 | Yes | Meetings, interviews - best accuracy |
| **MOSS End-to-End** | Silero | MOSS | pass-through | pass-through | No | MOSS does ASR + diarization in one pass |
| **Whisper Only** | Silero | Whisper Turbo | pass-through | pass-through | No | Fastest, single-speaker audio |

- **Whisper + Diarization**: Full pipeline. Best accuracy. Needs a free
  HuggingFace token (for Pyannote model access).
- **MOSS End-to-End**: MOSS does transcription + speaker diarization in a
  single pass. No HF token needed. Best when you want speakers without setup.
- **Whisper Only**: Just Whisper transcription. No speakers, no alignment.
  Fastest. Best for single-speaker audio or when you don't need speaker labels.

The selected mode is saved and restored across sessions.

---

## Architecture

```
native/
+-- src/vibevoice/
|   +-- main.py                          # Entry point + PyTorch auto-install
|   +-- pipeline/                        # Pipeline framework
|   |   +-- types.py                     # TranscriptSegment, Transcript, AsrOptions
|   |   +-- engines.py                   # Engine ABC + 5 interfaces (VAD/ASR/Align/Speaker/Export)
|   |   +-- pipeline.py                  # Sequential orchestrator with stage progress
|   |   +-- preprocessor.py              # Resample (16kHz) + mono + peak normalization
|   |   +-- adapters/
|   |       +-- silero_vad_engine.py     # Silero VAD (from torch.hub)
|   |       +-- whisper_asr_engine.py    # Whisper Large V3 Turbo
|   |       +-- moss_asr_engine.py       # MOSS-Transcribe-Diarize (AsrEngine wrapper)
|   |       +-- wav2vec2_alignment_engine.py  # Hungarian word-level alignment
|   |       +-- pyannote_speaker_engine.py    # Pyannote 3.1 speaker diarization
|   |       +-- export_engine.py         # Multi-format export (7 formats)
|   |       +-- passthrough_vad_engine.py     # Fallback VAD (no segmentation)
|   |       +-- passthrough_alignment_engine.py  # Fallback alignment
|   |       +-- passthrough_speaker_engine.py    # Fallback speaker (all "Speaker 1")
|   +-- asr/                             # Legacy ASR adapter layer
|   |   +-- types.py                     # AsrAdapter ABC, AsrModelMeta, options
|   |   +-- models.py                    # Model registry (2 models: MOSS + Whisper)
|   |   +-- model_manager.py             # GUI-facing facade
|   |   +-- adapters/
|   |       +-- moss_adapter.py          # MOSS-Transcribe-Diarize (legacy adapter)
|   |       +-- whisper_adapter.py       # Whisper (legacy adapter)
|   +-- ui/
|   |   +-- main_window.py               # Multi-page sidebar + QStackedWidget
|   |   +-- app_context.py               # Shared context (navigation + events)
|   |   +-- dark_theme.qss               # Dark theme stylesheet (px-based)
|   |   +-- icons/                       # Lucide SVG icons (monochrome)
|   |   +-- widgets/
|   |   |   +-- sidebar.py               # Left navigation (10 pages, Alt+1..9)
|   |   |   +-- waveform_indicator.py    # 9-bar animated equalizer
|   |   +-- pages/
|   |       +-- base_page.py             # Base page with header + content layout
|   |       +-- home_page.py             # Dashboard: quick actions + system overview
|   |       +-- transcription_page.py    # 3-mode selector + batch transcription
|   |       +-- live_page.py             # Live microphone transcription
|   |       +-- models_page.py           # Pipeline overview + 2 ASR models
|   |       +-- downloads_page.py        # Pipeline component downloads + cache
|   |       +-- export_page.py           # Export formats with preview
|   |       +-- history_page.py          # Searchable past jobs
|   |       +-- settings_page.py         # Settings + HF token + Test Token button
|   |       +-- diagnostics_page.py      # 12 pipeline health checks + GPU/disk
|   |       +-- about_page.py            # Pipeline architecture + modes + licenses
|   |       +-- pipeline_worker.py       # QThread: drives the pipeline (mode-aware)
|   +-- store/
|   |   +-- history.py                   # Transcription history persistence
|   |   +-- settings_store.py            # App settings persistence
|   +-- downloaders/
|   |   +-- huggingface_downloader.py    # HF model download + cache + token
|   +-- utils/
|       +-- gpu.py                       # GPU detection + auto-install cu128/cu121
|       +-- pytorch_installer.py         # Auto-install correct PyTorch build
|       +-- system_info.py               # CPU/RAM/GPU/VRAM/versions detection
|       +-- ffmpeg.py                    # FFmpeg detection + video audio extraction
+-- installer/
|   +-- vibevoice.iss                    # Inno Setup installer script
+-- setup_python.py                      # Post-install dependency setup
+-- requirements.txt                     # Python dependencies
+-- run.bat                              # Windows launcher (auto-installs everything)
+-- README.md                            # This file
```

### Key Principle: Pipeline Engine Layer

The GUI communicates **only** with the Pipeline Worker, which drives the
engines. Each engine implements a common interface:

- `VadEngine.detect(audio, sr) -> [(start, end), ...]`
- `AsrEngine.transcribe(audio, sr, options) -> [TranscriptSegment, ...]`
- `AlignmentEngine.align(segments, audio, sr) -> None` (enriches in-place)
- `SpeakerEngine.diarize(segments, audio, sr) -> None` (enriches in-place)
- `ExportEngine.export(transcript, format) -> bytes/path`

Adding a new ASR model requires only:
1. A new adapter implementing `AsrEngine` (in `pipeline/adapters/`)
2. A mode entry in `pipeline_worker.py` that selects it

**No GUI changes.**

---

## Supported Models

| Model | Engine | Size | Hungarian | Diarization | Mode |
|-------|--------|------|-----------|-------------|------|
| **MOSS Transcribe-Diarize** | moss | 2 GB | Yes | Yes (built-in) | MOSS End-to-End |
| **Whisper Large V3 Turbo** | whisper | 1.5 GB | Yes | No (uses Pyannote) | Whisper + Diarization / Whisper Only |

Only 2 models are registered - the app is focused on a clean, well-tested
pipeline rather than 8 competing models.

---

## Pipeline Components

| Stage | Engine | Model | Size | Source |
|-------|--------|-------|------|--------|
| VAD | SileroVadEngine | snakers4/silero-vad | ~10 MB | torch.hub |
| ASR | WhisperAsrEngine | openai/whisper-large-v3-turbo | ~1.5 GB | HuggingFace |
| ASR | MossAsrEngine | OpenMOSS-Team/MOSS-Transcribe-Diarize | ~2 GB | HuggingFace |
| Alignment | Wav2Vec2AlignmentEngine | jonatasgrosman/wav2vec2-large-xlsr-53-hungarian | ~1.2 GB | HuggingFace |
| Speaker | PyannoteSpeakerEngine | pyannote/speaker-diarization-3.1 | ~30 MB | HuggingFace (gated, needs HF token) |
| Export | MultiFormatExportEngine | - | - | Built-in (7 formats) |

### HF Token for Pyannote

Speaker diarization (Pyannote 3.1) requires a free HuggingFace token:
1. Register at huggingface.co (free)
2. Create an access token at huggingface.co/settings/tokens
3. Accept model conditions at huggingface.co/pyannote/speaker-diarization-3.1
   AND huggingface.co/pyannote/segmentation-3.0
4. Paste the token in Settings -> Storage -> HuggingFace Token
5. Click "Test Token" to verify everything works

The "Test Token" button checks: token format, pyannote.audio import, token
validity (whoami), and model conditions acceptance - with specific error
messages for each failure case.

---

## Whisper Advanced Options

When a Whisper mode is selected (Whisper + Diarization or Whisper Only), a
collapsible "Whisper Advanced Options" panel appears with:
- **Language**: auto-detect or 60+ languages
- **Hotwords**: custom vocabulary hints
- **Beam size**, **Temperature**, **Chunk length**, **Batch size**
- **Word timestamps**, **Condition on previous tokens**
- **Compression ratio threshold**, **No speech threshold**, **Logprob threshold**
- **Max new tokens** (capped to Whisper's 448 limit)

The panel is hidden for MOSS End-to-End mode (MOSS has its own options).

---

## GPU Policy

- Models **never run on CPU** - there is no CPU fallback
- `get_device()` returns `"cuda"` or raises `NoGpuError`
- If the installed PyTorch build doesn't support the GPU (e.g. cu121 on RTX 5070
  Blackwell), the app **automatically installs the correct build** (cu128)
- If no NVIDIA GPU is detected, the app shows a fatal error dialog and exits

---

## Quick Start (Developer)

### Prerequisites
- Python 3.12+
- NVIDIA GPU with CUDA 12.1+ (cu128 for RTX 50-series)
- Windows 11

### Install & Run

```powershell
# 1. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install PyTorch with CUDA
# For RTX 50-series (Blackwell):
pip install torch --index-url https://download.pytorch.org/whl/cu128
# For all other NVIDIA GPUs:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Run
python -m vibevoice.main
```

Or simply double-click `run.bat` - it auto-installs everything.

---

## Building the Installer

### Prerequisites
- [Inno Setup](https://jrsoftware.org/isdl.php) 6.2+
- Python 3.12 embeddable package

### Build

```powershell
iscc installer\vibevoice.iss
```

The installer will:
1. Install embedded Python
2. Install all dependencies (including correct CUDA PyTorch)
3. Create desktop + Start Menu shortcuts
4. Launch the application

The user only needs to click: **Next -> Next -> Finish**.

---

## Export Formats

| Format | Description |
|--------|-------------|
| TXT | Plain text |
| SRT | Subtitle format with timestamps |
| JSON | Structured JSON with segments + metadata |
| VTT | Web Video Text Tracks |
| CSV | Comma-separated values |
| Markdown | Markdown with headers |
| DOCX | Microsoft Word (requires python-docx) |

---

## Diagnostics

The Diagnostics page runs 12 pipeline health checks:
Python, PyTorch, CUDA, GPU, PySide6, QtSvg, Silero VAD, Whisper (cached?),
wav2vec2 Alignment (cached?), Pyannote + HF Token, FFmpeg, sounddevice.

Plus: model cache info (all pipeline components), disk usage, GPU details
with VRAM bar, and a full diagnostic report export.

---

## Technology Stack

- **Framework**: Python 3.12+ / PySide6 (Qt6)
- **AI**: PyTorch + HuggingFace Transformers
- **VAD**: Silero VAD (torch.hub)
- **ASR**: OpenAI Whisper Large V3 Turbo + MOSS-Transcribe-Diarize
- **Alignment**: wav2vec2-large-xlsr-53-hungarian
- **Diarization**: Pyannote.audio 3.1
- **GPU**: NVIDIA CUDA (cu128 for Blackwell, cu121 for others)
- **Audio**: librosa + soundfile + sounddevice + FFmpeg
- **Export**: python-docx + built-in formatters
- **Installer**: Inno Setup

---

## License

MIT - see [LICENSE](LICENSE) file.

---

## Support

- **Issues**: https://github.com/AGE-T/VVoice-dev/issues
- **Source Code**: https://github.com/AGE-T/VVoice-dev
