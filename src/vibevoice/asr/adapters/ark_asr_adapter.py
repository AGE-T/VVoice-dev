"""VibeVoice Studio — ARK-ASR-3B Adapter (offline, transformers).

Model: AutoArk-AI/ARK-ASR-3B
Class: AutoModelForCausalLM + AutoProcessor + AutoTokenizer (trust_remote_code=True)
Sampling rate: 16000 Hz
Languages: 19 languages including Hungarian (hu)

CRITICAL FIX: removed bad_words_ids (caused 4096-token loops → 31 chars).
Now uses repetition_penalty + no_repeat_ngram_size + max_new_tokens=1024.
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


class ArkAsrAdapter(AsrAdapter):
    """Offline adapter for ARK-ASR-3B via transformers."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "AutoArk-AI/ARK-ASR-3B"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        stages = ["Downloading", "Loading processor & tokenizer", "Loading model", "Ready"]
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
            import subprocess, sys
            for pkg in ["sentencepiece", "tiktoken"]:
                try:
                    __import__(pkg)
                except ImportError:
                    subprocess.run([sys.executable, "-m", "pip", "install", pkg,
                                   "--only-binary", ":all:"], capture_output=True)
                    try:
                        __import__(pkg)
                    except ImportError:
                        subprocess.run([sys.executable, "-m", "pip", "install", pkg],
                                       capture_output=True)

            from transformers import AutoProcessor, AutoTokenizer  # type: ignore
            self._processor = AutoProcessor.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True)

        elif stage_index == 2:
            from transformers import AutoModelForCausalLM  # type: ignore
            kwargs = {
                "cache_dir": cache_dir,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
                "attn_implementation": "sdpa",
            }
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.hf_repo_id, dtype=dtype, **kwargs)
            except TypeError:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.hf_repo_id, torch_dtype=dtype, **kwargs)
            self._model = self._model.to(device)
            self._model.eval()
            self._device = device

    async def unload(self) -> None:
        import gc, torch  # type: ignore
        self._model = None; self._processor = None; self._tokenizer = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("ARK-ASR not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        import torch  # type: ignore

        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        prompt_text = "Please transcribe this audio."
        if options.hotwords and options.hotwords.strip():
            prompt_text = f"Please transcribe this audio. Context: {options.hotwords.strip()}"

        conversation = [{"role": "user", "content": [
            {"type": "audio", "path": audio_path},
            {"type": "text", "text": prompt_text},
        ]}]

        inputs = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True, return_tensors="pt",
            sampling_rate=16000, audio_padding="longest",
            text_kwargs={"padding": "longest"},
            audio_max_length=600 * 16000,  # 10 minutes max
        )
        inputs = inputs.to(self._device)
        if "audios" in inputs:
            model_dtype = next(self._model.parameters()).dtype
            inputs["audios"] = inputs["audios"].to(dtype=model_dtype)

        # CRITICAL: NO bad_words_ids (caused 4096-token loops → 31 chars).
        # Use repetition_penalty + no_repeat_ngram_size instead.
        generate_kwargs = dict(
            do_sample=False,
            max_new_tokens=1024,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )

        with torch.inference_mode():
            outputs = self._model.generate(**inputs, **generate_kwargs)

        decoded_outputs = self._tokenizer.batch_decode(
            outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

        text = decoded_outputs[0].strip() if decoded_outputs else ""

        return AsrTranscribeResult(
            text=text,
            language=options.language if options.language != "auto" else None,
        )
