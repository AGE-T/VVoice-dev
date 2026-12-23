"""
VibeVoice Studio — HuggingFace Model Downloader

Downloads and caches models from the HuggingFace Hub. Models are managed
entirely by the application — users never manually install models.

The model storage location is configurable. By default it's:
    %APPDATA%/VibeVoiceStudio/models/

But the user can change it via the UI (e.g. to an external drive for the
large 9.7 GB models). Previously downloaded models in any folder can be
loaded by pointing the storage path to that folder.

Supports HuggingFace authentication tokens for gated/private models.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Callable, Optional

# Config file for persisting the model storage path.
_CONFIG_DIR = Path(os.environ.get("APPDATA", Path.home())) / "VibeVoiceStudio"
_CONFIG_FILE = _CONFIG_DIR / "settings.json"
_TOKEN_FILE = _CONFIG_DIR / "hf_token.txt"


def _load_settings() -> dict:
    """Load the persisted settings."""
    try:
        if _CONFIG_FILE.exists():
            return json.loads(_CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_settings(data: dict) -> None:
    """Persist settings."""
    try:
        _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        _CONFIG_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def get_models_dir() -> Path:
    """Return the configured model storage directory.
    Users can change this via the UI to store models on any drive."""
    settings = _load_settings()
    custom = settings.get("models_dir")
    if custom:
        p = Path(custom)
        p.mkdir(parents=True, exist_ok=True)
        return p
    # Default: %APPDATA%/VibeVoiceStudio/models
    default = _CONFIG_DIR / "models"
    default.mkdir(parents=True, exist_ok=True)
    return default


def set_models_dir(path: str) -> None:
    """Set a custom model storage directory (persisted)."""
    settings = _load_settings()
    settings["models_dir"] = path
    _save_settings(settings)


def get_model_path(repo_id: str) -> Path:
    """Return the local cache path for a HuggingFace repo."""
    safe_name = repo_id.replace("/", "_")
    return get_models_dir() / safe_name


def is_model_cached(repo_id: str) -> bool:
    """Check if a model is already downloaded.

    Checks TWO locations:
    1. VibeVoice cache (get_models_dir() / safe_name) - used by download_model()
    2. HuggingFace default cache (~/.cache/huggingface/hub/models--org--model/)
       - used by Pipeline.from_pretrained() and Wav2Vec2ForCTC.from_pretrained()

    This is necessary because the pipeline engines (Pyannote, wav2vec2, Whisper)
    load models via from_pretrained() which uses the HF cache, NOT the VibeVoice
    cache. Without checking the HF cache, the Downloads page would always show
    "Not downloaded" even after the model was loaded successfully.
    """
    # 1. Check VibeVoice cache
    p = get_model_path(repo_id)
    if p.exists() and (
        (p / "config.json").exists()
        or any(p.glob("*.safetensors"))
        or any(p.glob("*.bin"))
        or any(p.glob("*.yaml"))  # Pyannote config.yaml
    ):
        return True

    # 2. Check HuggingFace default cache
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore
        # try_to_load_from_cache returns a path if the file is cached,
        # or None/commit_hash if not. We check for config.json as a proxy
        # for "is this model downloaded".
        # For Pyannote (which has config.yaml, not config.json), also check yaml.
        for filename in ("config.json", "config.yaml", "model.safetensors",
                         "pytorch_model.bin", "processor_config.json"):
            try:
                result = try_to_load_from_cache(
                    repo_id=repo_id,
                    filename=filename,
                )
                # result is None if not cached, or a path string if cached
                if result is not None and not isinstance(result, type(None)):
                    return True
            except Exception:
                pass
    except ImportError:
        pass

    # 3. Fallback: check the HF cache directory directly (if huggingface_hub
    # is not available or try_to_load_from_cache doesn't work)
    try:
        import os
        hf_cache = os.environ.get(
            "HF_HOME",
            os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
        )
        hf_hub_cache = os.path.join(hf_cache, "hub")
        # HF cache structure: models--<org>--<model>/
        safe_name = "models--" + repo_id.replace("/", "--")
        model_cache_dir = os.path.join(hf_hub_cache, safe_name)
        if os.path.isdir(model_cache_dir):
            # Check if there's a snapshots/ folder with actual files
            snapshots = os.path.join(model_cache_dir, "snapshots")
            if os.path.isdir(snapshots):
                for commit in os.listdir(snapshots):
                    commit_dir = os.path.join(snapshots, commit)
                    if os.path.isdir(commit_dir) and any(os.scandir(commit_dir)):
                        return True
    except Exception:
        pass

    return False


def find_model_in_path(repo_id: str, search_path: Path) -> Optional[Path]:
    """Search for a model in a specific path. Returns the path if found."""
    safe_name = repo_id.replace("/", "_")
    candidate = search_path / safe_name
    if candidate.exists() and any(candidate.iterdir()):
        return candidate
    # Also check if the path itself is the model (e.g. user pointed to the
    # exact folder containing config.json)
    if search_path.exists() and (search_path / "config.json").exists():
        return search_path
    return None


def get_hf_token() -> Optional[str]:
    """Get the HuggingFace token from env var, stored file, or huggingface_hub."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    if _TOKEN_FILE.exists():
        token = _TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    try:
        from huggingface_hub import HfFolder  # type: ignore
        token = HfFolder.get_token()
        if token:
            return token
    except Exception:
        pass
    return None


def save_hf_token(token: str) -> None:
    """Persist a HuggingFace token for future sessions."""
    _TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    _TOKEN_FILE.write_text(token.strip(), encoding="utf-8")


def has_hf_token() -> bool:
    """Check if a HuggingFace token is available."""
    return get_hf_token() is not None


async def download_model(
    repo_id: str,
    on_progress: Optional[Callable[[float], None]] = None,
    token: Optional[str] = None,
) -> Path:
    """
    Download a model from HuggingFace Hub to the configured models directory.
    If already cached, returns immediately.
    Uses the provided token, or falls back to stored/env token for gated repos.
    """
    if is_model_cached(repo_id):
        on_progress and on_progress(100.0)
        return get_model_path(repo_id)

    # Run the blocking HuggingFace download on a background thread.
    return await asyncio.to_thread(_download_sync, repo_id, on_progress, token)


def _download_sync(
    repo_id: str,
    on_progress: Optional[Callable[[float], None]] = None,
    token: Optional[str] = None,
) -> Path:
    """Blocking HuggingFace download — runs on a worker thread."""
    from huggingface_hub import snapshot_download  # type: ignore

    local_path = get_model_path(repo_id)
    local_path.mkdir(parents=True, exist_ok=True)

    kwargs = {
        "repo_id": repo_id,
        "local_dir": str(local_path),
        # The same weights in another format (6 GB for Canary), and pictures.
        "ignore_patterns": ["*.nemo", "*.png"],
    }
    if token is None:
        token = get_hf_token()
    if token:
        kwargs["token"] = token

    result = snapshot_download(**kwargs)

    on_progress and on_progress(100.0)
    return Path(result)
