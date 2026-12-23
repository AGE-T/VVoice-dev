"""VibeVoice Studio — Qwen3-ASR-1.7B-hf Adapter (offline, transformers native).

Model: Qwen/Qwen3-ASR-1.7B-hf
Class: AutoModelForMultimodalLM + AutoProcessor (NATIVE, NO trust_remote_code)
API: processor.apply_transcription_request(audio=path, language="Hungarian", prompt=hotwords)
      processor.decode(generated_ids, return_format="transcription_only")
max_new_tokens=8192 for long audio.
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


# Language code → language name (Qwen3-ASR expects full names)
_LANG_NAMES = {
    "auto": None, "en": "English", "zh": "Chinese", "es": "Spanish",
    "fr": "French", "de": "German", "hu": "Hungarian", "ja": "Japanese",
    "ko": "Korean", "ru": "Russian", "ar": "Arabic", "hi": "Hindi",
    "pt": "Portuguese", "it": "Italian", "yue": "Cantonese", "id": "Indonesian",
    "th": "Thai", "vi": "Vietnamese", "tr": "Turkish", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish",
    "pl": "Polish", "cs": "Czech", "el": "Greek", "ro": "Romanian",
    "fa": "Persian", "fil": "Filipino", "mk": "Macedonian",
}


class Qwen3AsrAdapter(AsrAdapter):
    """Offline adapter for Qwen3-ASR-1.7B-hf (native transformers API)."""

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
        return self._meta.hf_repo_id or "Qwen/Qwen3-ASR-1.7B-hf"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        stages = ["Downloading", "Loading processor", "Loading model", "Ready"]
        try:
            self._state = AsrAdapterState.DOWNLOADING
            download_cb = None
            if on_progress:
                download_cb = lambda pct: on_progress(AsrLoadStage(0, len(stages), stages[0], pct))
            await download_model(repo_id=self.hf_repo_id, on_progress=download_cb)

            self._state = AsrAdapterState.LOADING
            for i in range(1, len(stages)):
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 0.0))
                await asyncio.to_thread(self._load_stage, i)
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_stage(self, stage_index: int) -> None:
        import torch  # type: ignore
        cache_dir = str(get_model_path(self.hf_repo_id))
        device = get_device()  # Always "cuda" or raises
        dtype = torch.bfloat16  # GPU always available

        if stage_index == 1:
            from transformers import AutoProcessor  # type: ignore
            self._processor = AutoProcessor.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir)

        elif stage_index == 2:
            from transformers import AutoModelForMultimodalLM  # type: ignore
            try:
                self._model = AutoModelForMultimodalLM.from_pretrained(
                    self.hf_repo_id, dtype=dtype, low_cpu_mem_usage=True,
                    cache_dir=cache_dir)
            except TypeError:
                self._model = AutoModelForMultimodalLM.from_pretrained(
                    self.hf_repo_id, torch_dtype=dtype, low_cpu_mem_usage=True,
                    cache_dir=cache_dir)
            self._model = self._model.to(device)
            self._model.eval()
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
            raise RuntimeError("Qwen3-ASR not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        import torch  # type: ignore

        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        request_kwargs = {"audio": audio_path}
        # Pass language as full name
        lang_name = _LANG_NAMES.get(options.language)
        if lang_name:
            request_kwargs["language"] = lang_name
        # Pass hotwords as prompt
        if options.hotwords and options.hotwords.strip():
            request_kwargs["prompt"] = options.hotwords.strip()

        inputs = self._processor.apply_transcription_request(**request_kwargs)
        inputs = inputs.to(self._model.device, self._model.dtype)

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output_ids = self._model.generate(**inputs, max_new_tokens=8192)

        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

        text = ""
        try:
            text = self._processor.decode(
                generated_ids, return_format="transcription_only")[0]
        except (TypeError, ValueError):
            try:
                text = self._processor.batch_decode(
                    generated_ids, skip_special_tokens=True)[0]
            except Exception:
                text = self._processor.decode(generated_ids[0])
            text = text.strip()

        return AsrTranscribeResult(
            text=text,
            language=options.language if options.language != "auto" else None,
        )
