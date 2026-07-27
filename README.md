[README.md](https://github.com/user-attachments/files/30418222/README.md)
# VibeVoice Studio — Native Desktop Build

A professional native Windows AI Audio Workstation for offline speech recognition.

This is the **native desktop build** of VibeVoice Studio, built with Python 3.12+,
PySide6 (Qt6), PyTorch, and CUDA. It is architecturally aligned with the
Next.js web build — both share the same ASR Adapter Layer and Model Manager
patterns, so models and adapters can be ported between runtimes.

---

## Architecture

```
native/
├── src/vibevoice/
│   ├── main.py                      # Entry point
│   ├── asr/                         # ASR Adapter Layer (mirrors TypeScript)
│   │   ├── types.py                 # AsrAdapter interface, AsrModelMeta, etc.
│   │   ├── models.py                # Model registry (7 models)
│   │   ├── model_manager.py         # GUI-facing facade
│   │   ├── adapter_factory.py       # Maps model id → adapter instance
│   │   └── adapters/
│   │       ├── vibevoice_adapter.py # Dubedo/VibeVoice-ASR INT8 (PyTorch)
│   │       ├── whisper_adapter.py   # OpenAI Whisper Large V3 (transformers)
│   │       ├── parakeet_adapter.py  # NVIDIA Parakeet TDT (NeMo)
│   │       ├── canary_adapter.py    # NVIDIA Canary 1B (NeMo)
│   │       ├── moonshine_adapter.py # Moonshine Base (ONNX/PyTorch)
│   │       ├── owsm_adapter.py      # OWSM v3.1 (espnet)
│   │       └── cloud_adapter.py     # Z.ai Cloud ASR (fallback)
│   ├── ui/
│   │   └── main_window.py           # PySide6 main window
│   ├── workers/
│   │   └── transcription_worker.py  # QThread background worker (in main_window.py)
│   ├── exporters/                   # TXT/DOCX/JSON/SRT/VTT export (not yet ported)
│   ├── downloaders/
│   │   └── huggingface_downloader.py # Model download + cache
│   └── utils/
│       └── gpu.py                   # CUDA compatibility validator
├── installer/
│   └── vibevoice.iss                # Inno Setup installer script
├── requirements.txt
├── run.bat                          # Windows launcher
└── README.md                        # This file
```

### Key Principle: ASR Adapter Layer

The GUI communicates **only** with the Model Manager, which talks to adapters.
Adding a new ASR model requires only:

1. A new adapter implementing `AsrAdapter` (in `asr/adapters/`)
2. A registry entry (in `asr/models.py`)
3. A factory branch (in `asr/adapter_factory.py`)

**No GUI changes.**

This mirrors the TypeScript `AsrAdapter` interface in
`src/lib/vibevoice/asr/types.ts` — the same design patterns apply to both
runtimes.

---

## Supported Models

| Model | Engine | Size | Quantization | Offline |
|---|---|---|---|---|
| Dubedo VibeVoice-ASR INT8 | vibevoice | 9.7 GB | INT8 | ✅ |
| OpenAI Whisper Large V3 | whisper | 3.1 GB | FP16 | ✅ |
| NVIDIA Parakeet TDT | parakeet | 1.2 GB | FP16 | ✅ |
| NVIDIA Canary 1B | canary | 1.6 GB | FP16 | ✅ |
| Moonshine Base | moonshine | 270 MB | FP16 | ✅ |
| OWSM v3.1 | owsm | 3.0 GB | FP16 | ✅ |
| Z.ai Cloud ASR | zai-cloud | 0 | cloud | ❌ |

---

## GPU Policy

Per the spec's GPU policy, this build:
- Does **NOT** hardcode architecture rules
- Does **NOT** assume Compute Capability >= 10 means unsupported
- Validates compatibility **before** the first CUDA operation
- Raises a **clear error with install instructions** if incompatible
- Never poisons the CUDA context
- Uses CPU only when the user explicitly selects it or no NVIDIA GPU exists

See `src/vibevoice/utils/gpu.py` for the implementation.

---

## Quick Start (Developer)

### Prerequisites
- Python 3.12+
- NVIDIA GPU with CUDA 12.1+ (or CPU mode)
- Windows 11

### Install & Run

```powershell
# 1. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install PyTorch with CUDA (adjust cu121 for your CUDA version)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Run
python -m vibevoice.main
```

---

## Building the Installer

### Prerequisites
- [Inno Setup](https://jrsoftware.org/isdl.php) 6.2+
- Python 3.12 embeddable package (download and place in `installer/python-3.12-embed-amd64/`)

### Build

```powershell
# Compile the installer
iscc installer\vibevoice.iss
```

The installer (`VibeVoiceStudio-1.0.0-setup.exe`) will be in `dist/`.

### What the installer does
1. Installs embedded Python 3.12
2. Creates a virtual environment
3. Installs all Python dependencies
4. Installs CUDA-compatible PyTorch
5. Downloads the selected ASR model (9.7 GB)
6. Verifies installation
7. Creates desktop + Start Menu shortcuts
8. Launches the application

The user only needs to click: **Next → Next → Finish**.

---

## Compatibility with the Next.js Web Build

Both builds share the same architecture:

| Concept | TypeScript (Web) | Python (Native) |
|---|---|---|
| Adapter interface | `AsrAdapter` in `asr/types.ts` | `AsrAdapter` in `asr/types.py` |
| Model registry | `asr/models.ts` | `asr/models.py` |
| Model Manager | `asr/model-manager.ts` | `asr/model_manager.py` |
| Adapter factory | `asr/adapter-factory.ts` | `asr/adapter_factory.py` |
| Cloud adapter | `zai-cloud-adapter.ts` | `adapters/cloud_adapter.py` |
| GUI talks to | Model Manager only | Model Manager only |

The `AsrAdapter` interface methods are identical:
- `load(on_progress)` — download + load the model
- `unload()` — free memory
- `transcribe(audio, options)` — run inference
- `get_state()` — lifecycle state
- `meta` — model metadata

This means a model adapter written for the native build can be ported to the
web build (and vice versa) by translating the same interface — the GUI,
store/state, and export logic don't change.
