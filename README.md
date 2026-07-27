[README.md](https://github.com/user-attachments/files/30418468/README.md)
# VibeVoice Studio — Professional Offline Speech Studio

A professional, native Windows 11 desktop application for fully offline speech
processing. Built with Python 3.12+, PySide6 (Qt6), PyTorch, and CUDA.

---

## Features

- **Multi-page sidebar UI** — 10 pages (Home, Transcription, Live, Models,
  Downloads, Export, History, Settings, Diagnostics, About)
- **Offline AI inference** — no internet required after model download
- **NVIDIA GPU acceleration** — automatic cu128/cu121 detection for RTX 50-series
- **Multiple ASR engines** — modular adapter architecture
- **Speaker diarization** — speaker-separated transcripts with labels
- **Timestamp generation** — per-segment start/end timestamps
- **Long-form transcription** — up to 90 minutes in a single pass (MOSS)
- **Batch processing** — queue multiple files
- **FFmpeg integration** — audio extraction from video files (MP4, MOV, MKV)
- **Export formats** — TXT, DOCX, PDF, Markdown, SRT, VTT, CSV, JSON, Clipboard
- **History** — searchable past jobs with re-open/duplicate/export
- **Diagnostics** — 13 dependency checks, GPU/VRAM/disk monitoring
- **Settings persistence** — all preferences saved to `%APPDATA%`
- **Automatic model management** — download, verify, remove from the UI
- **No manual installation** — `run.bat` auto-installs all dependencies
- **No CPU fallback** — models run on GPU or the app fails with a clear error

---

## Architecture

```
native/
├── src/vibevoice/
│   ├── main.py                          # Entry point + PyTorch auto-install
│   ├── asr/                             # ASR Adapter Layer
│   │   ├── types.py                     # AsrAdapter ABC, AsrModelMeta, options
│   │   ├── models.py                    # Model registry (6 available + 4 unavailable)
│   │   ├── model_manager.py             # GUI-facing facade
│   │   ├── adapter_factory.py           # Engine ID → adapter class mapping
│   │   └── adapters/
│   │       ├── moss_adapter.py          # OpenMOSS MOSS-Transcribe-Diarize (recommended)
│   │       ├── whisper_adapter.py       # OpenAI Whisper Large V3 Turbo
│   │       ├── qwen3_asr_adapter.py     # Alibaba Qwen3-ASR-1.7B
│   │       ├── ark_asr_adapter.py       # ARK-ASR-3B
│   │       ├── fun_asr_adapter.py       # Fun-ASR-MLT-Nano
│   │       ├── vibevoice_adapter.py     # VibeVoice NF4/INT8 (unavailable — crashes)
│   │       ├── cloud_adapter.py         # Z.ai Cloud ASR
│   │       ├── parakeet_adapter.py      # NVIDIA Parakeet (legacy)
│   │       ├── moonshine_adapter.py     # Moonshine (legacy)
│   │       ├── canary_adapter.py        # NVIDIA Canary (unavailable — NeMo)
│   │       └── owsm_adapter.py          # OWSM (unavailable — espnet)
│   ├── ui/
│   │   ├── main_window.py               # Multi-page sidebar + QStackedWidget
│   │   ├── app_context.py               # Shared context (navigation + events)
│   │   ├── dark_theme.qss               # Refined dark theme stylesheet
│   │   ├── widgets/
│   │   │   └── sidebar.py               # Left navigation (10 pages, Alt+1..9)
│   │   └── pages/
│   │       ├── base_page.py             # Base page with header + content layout
│   │       ├── home_page.py             # Dashboard: system overview + quick actions
│   │       ├── transcription_page.py    # Batch transcription + Whisper options
│   │       ├── live_page.py             # Live transcription (coming soon)
│   │       ├── models_page.py           # Model manager: install/load/verify/remove
│   │       ├── downloads_page.py        # Download status + cache management
│   │       ├── export_page.py           # 9 export formats with live preview
│   │       ├── history_page.py          # Searchable past jobs
│   │       ├── settings_page.py         # 9 sections, instant-save
│   │       ├── diagnostics_page.py      # 13 dependency checks + GPU/disk health
│   │       └── about_page.py            # App info + tech stack + licenses
│   ├── store/
│   │   ├── history.py                   # Transcription history persistence
│   │   └── settings_store.py            # App settings persistence
│   ├── downloaders/
│   │   └── huggingface_downloader.py    # HF model download + cache + token
│   └── utils/
│       ├── gpu.py                       # GPU detection + auto-install cu128/cu121
│       ├── pytorch_installer.py         # Auto-install correct PyTorch build
│       ├── system_info.py               # CPU/RAM/GPU/VRAM/versions detection
│       └── ffmpeg.py                    # FFmpeg detection + video audio extraction
├── installer/
│   └── vibevoice.iss                    # Inno Setup installer script
├── setup_python.py                      # Post-install dependency setup
├── requirements.txt                     # Python dependencies
├── run.bat                              # Windows launcher (auto-installs everything)
└── README.md                            # This file
```

### Key Principle: ASR Adapter Layer

The GUI communicates **only** with the Model Manager, which talks to adapters.
Adding a new ASR model requires only:

1. A new adapter implementing `AsrAdapter` (in `asr/adapters/`)
2. A registry entry (in `asr/models.py`)
3. A factory branch (in `asr/adapter_factory.py`)

**No GUI changes.**

---

## Supported Models

| Model | Engine | Size | Hungarian | Diarization | Status |
|-------|--------|------|-----------|-------------|--------|
| **MOSS Transcribe-Diarize** | moss | 2 GB | ✅ | ✅ | ✅ Recommended |
| Whisper Large V3 Turbo | whisper | 1.5 GB | ✅ | ❌ | ✅ Available |
| Qwen3-ASR-1.7B | qwen3-asr | 3.5 GB | ✅ | ❌ | ✅ Available |
| ARK-ASR-3B | ark-asr | 6.1 GB | ✅ | ❌ | ✅ Available |
| Fun-ASR-MLT-Nano | fun-asr | 0.8 GB | ✅ | ❌ | ✅ Available |
| Z.ai Cloud ASR | zai-cloud | 0 | ✅ | ❌ | ✅ Available |
| VibeVoice NF4 | vibevoice | 5.5 GB | ✅ | ✅ | ❌ Unavailable (FP4 crash) |
| VibeVoice INT8 | vibevoice | 9.7 GB | ✅ | ❌ | ❌ Unavailable (crash) |
| NVIDIA Canary 1B | canary | 1.6 GB | ❌ | ❌ | ❌ Unavailable (NeMo/Linux) |
| OWSM v3.1 | owsm | 3.0 GB | ❌ | ❌ | ❌ Unavailable (espnet/Linux) |

### Whisper Advanced Options

When a Whisper model is loaded, a collapsible "Whisper Advanced Options" panel
appears with:
- **Task**: transcribe / translate to English
- **Beam size**: 1–10
- **Temperature**: comma-separated fallback ladder
- **Chunk length**: 10–60 seconds
- **Batch size**: 1–32
- **Word timestamps**: word-level vs sentence-level
- **Condition on previous tokens**: hallucination prevention
- **Compression ratio threshold**: 1.0–2.0
- **No speech threshold**: 0.0–1.0
- **Logprob threshold**: -5.0 to 0.0
- **Max new tokens**: 64–400 (capped to Whisper's 448 limit)

All options have explanatory tooltips and can be reset to defaults.
The panel is **locked by default** to prevent accidental scroll-wheel edits.

---

## GPU Policy

- Models **never run on CPU** — there is no CPU fallback
- `get_device()` returns `"cuda"` or raises `NoGpuError`
- If the installed PyTorch build doesn't support the GPU (e.g. cu121 on RTX 5070
  Blackwell), the app **automatically installs the correct build** (cu128)
- If no NVIDIA GPU is detected, the app shows a fatal error dialog and exits

---

## Quick Start (Developer)

### Prerequisites
- Python 3.11+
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

Or simply double-click `run.bat` — it auto-installs everything.

---

## Building the Installer

### Prerequisites
- [Inno Setup](https://jrsoftware.org/isdl.php) 6.2+
- Python 3.11 embeddable package

### Build

```powershell
iscc installer\vibevoice.iss
```

The installer will:
1. Install embedded Python
2. Install all dependencies (including correct CUDA PyTorch)
3. Download the default ASR model
4. Create desktop + Start Menu shortcuts
5. Launch the application

The user only needs to click: **Next → Next → Finish**.

---

## Export Formats

| Format | Description |
|--------|-------------|
| TXT | Plain text |
| DOCX | Microsoft Word (requires python-docx) |
| PDF | PDF document (requires reportlab) |
| Markdown | Markdown with headers |
| SRT | Subtitle format with timestamps |
| VTT | Web Video Text Tracks |
| CSV | Comma-separated values |
| JSON | Structured JSON with segments |
| Clipboard | Copy to system clipboard |

---

## Diagnostics

The Diagnostics page checks 13 dependencies:
Python, PyTorch, CUDA, GPU, Transformers, Bitsandbytes, FunASR, FFmpeg,
SentencePiece, Tokenizers, Accelerate, Librosa, PySide6.

Plus: model cache info, disk usage, GPU details with VRAM bar, and
environment validation (Blackwell detection, bitsandbytes version).

---

## Compatibility with the Web Build

Both builds share the same architecture:

| Concept | TypeScript (Web) | Python (Native) |
|---------|------------------|-----------------|
| Adapter interface | `AsrAdapter` in `types.ts` | `AsrAdapter` in `types.py` |
| Model registry | `models.ts` | `models.py` |
| Model Manager | `model-manager.ts` | `model_manager.py` |
| Adapter factory | `adapter-factory.ts` | `adapter_factory.py` |
| GUI talks to | Model Manager only | Model Manager only |

---

## Technology Stack

- **Framework**: Python 3.11+ / PySide6 (Qt6)
- **AI**: PyTorch + HuggingFace Transformers
- **GPU**: NVIDIA CUDA (cu128 for Blackwell, cu121 for others)
- **Audio**: librosa + soundfile + FFmpeg
- **Quantization**: bitsandbytes (NF4, INT8)
- **Export**: python-docx, reportlab
- **Installer**: Inno Setup

---

## License

MIT

---

## Support

If you find VibeVoice Studio useful, please consider supporting development:

☕ **[Buy me a coffee on Ko-fi](https://ko-fi.com/thomashoysgameaudio)**

Every contribution helps maintain the project and add new features. Thank you! ☕
