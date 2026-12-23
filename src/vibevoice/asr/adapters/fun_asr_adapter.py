"""VibeVoice Studio — Fun-ASR Adapter (offline, funasr library).

Models:
  - FunAudioLLM/Fun-ASR-MLT-Nano-2512 (31 languages incl. Hungarian, 800M)

Library: funasr (NOT transformers)
VRAM: ~2 GB
Features: Hotwords via generate(hotwords=[...]), VAD via vad_model="funasr/fsmn-vad"
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...utils.gpu import get_device


# Language code → Fun-ASR language name (Chinese names)
_LANG_MAP = {
    "auto": "auto", "zh": "中文", "en": "英文", "ja": "日文", "yue": "粤语",
    "ko": "韩文", "vi": "越南语", "id": "印尼语", "th": "泰语", "ms": "马来语",
    "fil": "菲律宾语", "ar": "阿拉伯语", "hi": "印地语", "bg": "保加利亚语",
    "hr": "克罗地亚语", "cs": "捷克语", "da": "丹麦语", "nl": "荷兰语",
    "et": "爱沙尼亚语", "fi": "芬兰语", "el": "希腊语", "hu": "匈牙利语",
    "ga": "爱尔兰语", "lv": "拉脱维亚语", "lt": "立陶宛语", "mt": "马耳他语",
    "pl": "波兰语", "pt": "葡萄牙语", "ro": "罗马尼亚语", "sk": "斯洛伐克语",
    "sl": "斯洛文尼亚语", "sv": "瑞典语",
}


class FunAsrAdapter(AsrAdapter):
    """Offline adapter for Fun-ASR via funasr library."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "FunAudioLLM/Fun-ASR-MLT-Nano-2512"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        stages = ["Downloading model", "Loading model", "Ready"]
        try:
            self._state = AsrAdapterState.DOWNLOADING
            if on_progress:
                on_progress(AsrLoadStage(0, len(stages), stages[0], 50.0))
            self._state = AsrAdapterState.LOADING
            await asyncio.to_thread(self._load_model)
            if on_progress:
                on_progress(AsrLoadStage(2, len(stages), stages[2], 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_model(self) -> None:
        import subprocess, sys
        for pkg in ["torchaudio", "funasr"]:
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

        from funasr import AutoModel  # type: ignore
        device = get_device()  # Always "cuda" or raises
        funasr_device = "cuda:0"  # GPU always available

        self._model = AutoModel(
            model=self.hf_repo_id, hub="hf", trust_remote_code=True,
            device=funasr_device,
            vad_model="funasr/fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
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
            raise RuntimeError("Fun-ASR not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        hotwords = []
        if options.hotwords and options.hotwords.strip():
            hotwords = [w.strip() for w in options.hotwords.replace("\n", ",").split(",") if w.strip()]

        language = _LANG_MAP.get(options.language, "auto")

        generate_kwargs = {
            "input": [audio_path], "cache": {}, "batch_size": 1,
            "language": language, "itn": True,
        }
        if hotwords:
            generate_kwargs["hotwords"] = hotwords

        res = self._model.generate(**generate_kwargs)
        text = res[0]["text"].strip() if res and res[0].get("text") else ""

        segments = []
        if res and "timestamp" in res[0]:
            for ts in res[0]["timestamp"]:
                segments.append({
                    "start": ts[0] / 1000.0, "end": ts[1] / 1000.0,
                    "text": ts[2] if len(ts) > 2 else "",
                })

        return AsrTranscribeResult(
            text=text,
            language=options.language if options.language != "auto" else None,
            segments=segments if segments else [],
        )
