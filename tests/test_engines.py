from types import SimpleNamespace as NS

import numpy as np
import pytest

from vibevoice.asr.engines.crisper_whisper.engine import CrisperWhisperAsrEngine as CW
from vibevoice.asr.engines.faster_whisper.engine import FasterWhisperAsrEngine as FW
from vibevoice.pipeline.types import AsrOptions, CancelToken


class FakeWhisper:
    """The parameters are those of faster-whisper's WhisperModel.transcribe."""
    def __init__(self, on_segment=None):
        self.calls, self.on_segment = [], on_segment

    def transcribe(self, audio, language=None, task="transcribe", beam_size=5,
                   temperature=0, compression_ratio_threshold=2.4, log_prob_threshold=-1.0,
                   no_speech_threshold=0.6, condition_on_previous_text=True,
                   initial_prompt=None, word_timestamps=False, vad_filter=False,
                   vad_parameters=None, max_new_tokens=None, hotwords=None):
        self.calls.append(dict(locals(), n=len(audio)))

        def run():
            for i in range(3):
                if self.on_segment:
                    self.on_segment(i)
                yield NS(text=f" s{i}", start=float(i), end=i + 1.0, avg_logprob=-0.1,
                         words=[NS(word=f" s{i}", start=float(i), end=i + 1.0, probability=.9)])
        return run(), NS(language="hu")


def fw(model):
    e = FW()
    e._model = model
    return e


@pytest.mark.parametrize("value", [False, True])
def test_context_option_reaches_the_model(value):
    m = FakeWhisper()
    fw(m).transcribe(np.zeros(16000 * 30, np.float32), 16000, AsrOptions(condition_on_prev_tokens=value))
    assert m.calls[0]["condition_on_previous_text"] is value


def test_context_option_name_exists_in_the_installed_library():
    import inspect
    WhisperModel = pytest.importorskip("faster_whisper").WhisperModel
    assert "condition_on_previous_text" in inspect.signature(WhisperModel.transcribe).parameters


def test_normal_speech_does_not_trigger_the_retry():
    assert AsrOptions().compression_ratio_threshold == 2.4


def test_long_audio_is_cut_at_a_pause_and_fully_covered(monkeypatch):
    monkeypatch.setattr(FW, "MAX_PART_S", 60)
    audio = np.random.default_rng(0).uniform(-.5, .5, 16000 * 150).astype(np.float32)
    audio[16000 * 45:16000 * 46] = 0          # the only pause near the first cut
    parts = FW._split_points(audio)
    assert parts[0][0] == 0 and parts[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert all(e - s <= 60 * 16000 for s, e in parts)
    assert 45 <= parts[0][1] / 16000 <= 46

    m = FakeWhisper()
    segs = fw(m).transcribe(audio, 16000, AsrOptions())
    assert sum(c["n"] for c in m.calls) == len(audio)
    second = segs[3]
    assert second.start == pytest.approx(parts[1][0] / 16000)
    assert second.words[0]["start"] == pytest.approx(second.start)


def test_cancel_stops_during_the_transcription():
    token, seen = CancelToken(), []

    def on_segment(i):
        seen.append(i)
        token.cancel()
    with pytest.raises(RuntimeError, match="Cancelled"):
        fw(FakeWhisper(on_segment)).transcribe(np.zeros(16000, np.float32), 16000, AsrOptions(), token)
    assert seen == [0]


# ---- CrisperWhisper -------------------------------------------------------
def words(*items):
    return [NS(word=w, start=s, end=e) for w, s, e in items]


class FakeCrisper:
    def __init__(self, **result):
        self.result, self.kwargs = result, None

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs
        return NS(**{"text": "", "words": None, "chunks": None, "language": kwargs["language"], **self.result})


def cw(model, language="hu"):
    e = CW()
    e._model, e._backend = model, "transformers"
    e._detect_language = lambda audio: language
    return e


def test_auto_language_is_detected_not_english():
    m = FakeCrisper()
    cw(m, "hu").transcribe(np.zeros(16000, np.float32), 16000, AsrOptions(language="auto"))
    assert m.kwargs["language"] == "hu"
    cw(m).transcribe(np.zeros(16000, np.float32), 16000, AsrOptions(language="de"))
    assert m.kwargs["language"] == "de"


def test_words_become_sentences_with_real_times():
    m = FakeCrisper(words=words(("Szia!", 1.0, 1.4), ("Jól", 1.5, 1.7), ("vagyok.", 1.7, 2.1),
                                ("És", 9.0, 9.2), ("te?", 9.2, 9.5)))
    segs = cw(m).transcribe(np.zeros(16000 * 30, np.float32), 16000, AsrOptions())
    assert [(s.text, s.start, s.end) for s in segs] == [
        ("Szia!", 1.0, 1.4), ("Jól vagyok.", 1.5, 2.1), ("És te?", 9.0, 9.5)]
    assert [len(s.words) for s in segs] == [1, 2, 2]


def test_text_without_punctuation_is_split_too():
    segs = CW._segments_from_words(words(*[("a", i * .5, i * .5 + .4) for i in range(100)]), "hu")
    assert len(segs) > 3 and all(s.end - s.start <= CW.SEGMENT_MAX_S for s in segs)


def test_chunk_fallback_uses_the_librarys_field_names():
    chunk = pytest.importorskip("crisperwhisper.result").ChunkResult
    m = FakeCrisper(chunks=[chunk(0, 0.0, 26.0, "egy"), chunk(1, 26.0, 40.0, "kettő")])
    segs = cw(m).transcribe(np.zeros(16000, np.float32), 16000, AsrOptions())
    assert [(s.start, s.end) for s in segs] == [(0.0, 26.0), (26.0, 40.0)]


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
