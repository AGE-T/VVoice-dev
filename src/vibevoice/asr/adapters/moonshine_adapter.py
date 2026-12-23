"""VibeVoice Studio — Moonshine Base Adapter (offline, transformers).

Uses AutoProcessor + AutoModelForSpeechSeq2Seq with trust_remote_code=True.
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


class MoonshineAdapter(AsrAdapter):
    """Offline adapter for Moonshine Base via transformers (trust_remote_code)."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._processor = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "UsefulSensors/moonshine-base"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        try:
            self._state = AsrAdapterState.DOWNLOADING
            await download_model(self.hf_repo_id)
            self._state = AsrAdapterState.LOADING
            await asyncio.to_thread(self._load_model)
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_model(self) -> None:
        """Load Moonshine via standard transformers with trust_remote_code."""
        import torch  # type: ignore
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq  # type: ignore

        device = get_device()
        cache_dir = str(get_model_path(self.hf_repo_id))
        dtype = torch.bfloat16 if "cuda" in str(device) else torch.float32

        self._processor = AutoProcessor.from_pretrained(
            self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True)
        try:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True,
                dtype=dtype, low_cpu_mem_usage=True)
        except TypeError:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True,
                torch_dtype=dtype, low_cpu_mem_usage=True)
        self._model = self._model.to(device)
        self._device = device

    async def unload(self) -> None:
        import gc, torch  # type: ignore
        self._model = None; self._processor = None; self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("Moonshine not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        import librosa, torch  # type: ignore
        audio, sr = librosa.load(audio_path, sr=16000)
        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        # Process audio
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")

        # Move to device and cast dtype
        model_inputs = {}
        for k, v in inputs.items():
            v = v.to(self._device)
            if v.is_floating_point() and "cuda" in str(self._device):
                v = v.to(torch.bfloat16)
            model_inputs[k] = v

        # Generate
        with torch.no_grad():
            generated_ids = self._model.generate(
                **model_inputs,
                max_new_tokens=200,
                num_beams=1,
                do_sample=False,
            )

        # Decode
        text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

        return AsrTranscribeResult(text=text, language="en")
