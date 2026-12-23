"""VibeVoice Studio — OWSM v3.1 Adapter (offline, espnet required).

IMPORTANT: espnet/owsm_v3.1 requires the espnet library. It CANNOT be loaded
with standard transformers. This adapter gives a clear error if espnet is missing.

Install: pip install espnet
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...utils.gpu import get_device


class OWSMAdapter(AsrAdapter):
    """Offline adapter for OWSM v3.1 — REQUIRES espnet."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta

    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "espnet/owsm_v3.1"

    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        try:
            self._state = AsrAdapterState.DOWNLOADING
            if on_progress:
                on_progress(AsrLoadStage(0, 3, "Loading espnet model", 50.0))
            self._state = AsrAdapterState.LOADING
            await asyncio.to_thread(self._load_model)
            if on_progress:
                on_progress(AsrLoadStage(2, 3, "Ready", 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_model(self) -> None:
        """Load OWSM via espnet — the ONLY way to use this model."""
        try:
            import torch  # type: ignore
            from espnet2.bin.asr_inference import Speech2Text  # type: ignore
        except ImportError:
            raise RuntimeError(
                "OWSM v3.1 requires the espnet library.\n\n"
                "Install it with:\n"
                "  pip install espnet\n\n"
                "This model uses an espnet-specific architecture that is NOT\n"
                "compatible with standard HuggingFace transformers."
            )

        device = get_device()
        self._model = Speech2Text.from_pretrained(
            self.hf_repo_id,
            device=device,
        )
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
            raise RuntimeError("OWSM not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")
        # espnet Speech2Text takes a file path or audio array
        import librosa  # type: ignore
        audio, sr = librosa.load(audio_path, sr=16000)
        result = self._model(audio, sr)
        # espnet returns a list of (text, token, token_int, hyp_object) tuples
        text = result[0][0].strip() if result else ""
        return AsrTranscribeResult(text=text, language=options.language)
