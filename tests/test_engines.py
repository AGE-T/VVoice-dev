import pytest


# ---- engine pool ----------------------------------------------------------
def test_failed_diarization_is_retried_and_reported_every_time(monkeypatch):
    from vibevoice.pipeline import engine_pool as ep
    pool, ok = ep.EnginePool(), []

    class Speaker(ep.PyannoteSpeakerEngine):
        def initialize(self): pass
        def load(self):
            if not ok:
                raise RuntimeError("no token")
            self._pipeline = object()
    monkeypatch.setattr(ep, "PyannoteSpeakerEngine", Speaker)
    for _ in range(2):
        assert pool.get_speaker("whisper_diarization")[1] == "pass-through"
        assert pool.get_fallback_error("whisper_diarization", "speaker")[0] == "no token"
    ok.append(1)
    assert pool.get_speaker("whisper_diarization")[1] == "pyannote"
    assert pool.get_fallback_error("whisper_diarization", "speaker") is None


def test_hour_long_timestamps():
    from vibevoice.pipeline.adapters.export_engine import MultiFormatExportEngine as X
    assert X._fmt_ts(65) == "01:05" and X._fmt_ts(3725) == "1:02:05"


def test_the_models_page_shares_the_pipelines_engine(monkeypatch):
    import asyncio
    from vibevoice.asr.model_manager import ModelManager
    from vibevoice.asr.registry import AsrEngineRegistry
    from vibevoice.asr.types import AsrAdapterState as State
    from vibevoice.pipeline.engine_pool import engine_pool
    made = []

    class Engine:
        __engine_id__ = "canary"
        def __init__(self): made.append(self); self.loaded = False
        def load(self): self.loaded = True
        def unload(self): self.loaded = False
        def is_ready(self): return self.loaded
    monkeypatch.setattr(AsrEngineRegistry, "create", lambda engine_id: Engine())
    monkeypatch.setattr(engine_pool, "_engines", {})
    manager = ModelManager()
    assert manager.active_state == State.UNLOADED
    asyncio.run(manager.load_active())
    assert manager.active_state == State.READY and engine_pool.get_asr() == (made[0], "canary")
    asyncio.run(manager.unload_active())
    assert manager.active_state == State.UNLOADED and not made[0].loaded and len(made) == 1
