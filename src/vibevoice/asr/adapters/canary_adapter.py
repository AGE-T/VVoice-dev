"""VibeVoice Studio — NVIDIA Canary 1B Adapter (offline, NeMo required).

IMPORTANT: nvidia/canary-1b-flash is a NeMo FastConformer model.
It CANNOT be loaded with standard transformers. REQUIRES nemo-toolkit.

Install: pip install nemo-toolkit[asr]
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...utils.gpu import get_device


class CanaryAdapter(AsrAdapter):
    """Offline adapter for NVIDIA Canary 1B — REQUIRES NeMo."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "nvidia/canary-1b-flash"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        try:
            self._state = AsrAdapterState.DOWNLOADING
            if on_progress:
                on_progress(AsrLoadStage(0, 3, "Loading NeMo model", 50.0))
            self._state = AsrAdapterState.LOADING
            await asyncio.to_thread(self._load_model)
            if on_progress:
                on_progress(AsrLoadStage(2, 3, "Ready", 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_model(self) -> None:
        """Load Canary via NeMo — the ONLY way to use this model."""
        try:
            import torch  # type: ignore
            import nemo.collections.asr as nemo_asr  # type: ignore
        except ImportError:
            raise RuntimeError(
                "NVIDIA Canary requires the NeMo toolkit.\n\n"
                "Install it with:\n"
                "  pip install nemo-toolkit[asr]\n\n"
                "This model uses a FastConformer architecture that is NOT\n"
                "compatible with standard HuggingFace transformers."
            )

        device = get_device()
        self._model = nemo_asr.models.ASRModel.from_pretrained(
            self.hf_repo_id, map_location=device)
        if "cuda" in str(device):
            self._model = self._model.to(device)
        self._device = device

    async def unload(self) -> None:
        import gc, torch  # type: ignore
        self._model = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("Canary not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")
        result = self._model.transcribe([audio_path])
        text = result[0].strip() if result else ""
        return AsrTranscribeResult(text=text, language=options.language)
