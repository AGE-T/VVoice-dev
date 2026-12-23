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
