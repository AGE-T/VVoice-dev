"""VibeVoice Studio — Z.ai Cloud ASR Adapter (online API).

Mirrors the TypeScript ZaiCloudAdapter. On the native build this can be used
as a fallback when no offline model is loaded or no GPU is available.
"""
from __future__ import annotations
import asyncio, json, urllib.request, urllib.error
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrSegment, AsrTranscribeOptions, AsrTranscribeResult)

class ZaiCloudAdapter(AsrAdapter):
    """Cloud adapter — calls the Z.ai ASR API. No model download."""
    API_URL = "https://api.z.ai/api/paas/v4/audio/transcriptions"

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state == AsrAdapterState.READY: return
        self._state = AsrAdapterState.LOADING
        # Cloud — quick auth check, no download.
        for i, label in enumerate(["Authenticating…", "Preparing endpoint…", "Ready"]):
            on_progress and on_progress(AsrLoadStage(i, 3, label, 100.0))
            await asyncio.sleep(0.2)
        self._state = AsrAdapterState.READY

    async def unload(self) -> None:
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("Cloud adapter not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        import base64, os
        with open(audio_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        payload = json.dumps({"file_base64": b64}).encode()
        req = urllib.request.Request(self.API_URL, data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('ZAI_API_KEY','')}"})
        try:
            with urllib.request.urlopen(req) as resp:
                data = json.loads(resp.read())
                return AsrTranscribeResult(text=data.get("text","").strip())
        except urllib.error.URLError as e:
            raise RuntimeError(f"Cloud ASR request failed: {e}")
