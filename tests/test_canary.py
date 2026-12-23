"""Canary engine: everything around the model, with a stand-in for the model."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from vibevoice.asr.engines.canary import engine as canary
from vibevoice.asr.engines.canary.chunks import MAX_CHUNK_S, SAMPLE_RATE, make_chunks
from vibevoice.asr.engines.canary.engine import CanaryAsrEngine, looks_looped
from vibevoice.asr.engines.canary.timing import token_frames
from vibevoice.asr.segments import segments_from_words
from vibevoice.pipeline.engines import EngineRuntimeError
from vibevoice.pipeline.types import AsrOptions, CancelToken


class Model:
    batch = 8

    def shrink(self):
        if self.batch == 1:
            return False
        self.batch //= 2
        return True

    def prompt(self, language, target):
        return [1]

    def write(self, pieces, prompt, limit, **extra):
        return [NS(tokens=len(p)) for p in pieces]


class Fake(CanaryAsrEngine):
    def __init__(self, fail_above=99):
        super().__init__()
        self._model, self.batches, self.fail_above = Model(), [], fail_above

    def _detect_language(self, audio, chunks):
        return "hu"

    def _run_batch(self, pieces, language, target):
        if len(pieces) > self.fail_above:
            raise RuntimeError("x")
        self.batches.append((len(pieces), language, target))
        # The first sample of every chunk names it.
        return [[{"text": f"w{int(p[0])}.", "start": 0.5, "end": 1.0, "confidence": 0.9}] for p in pieces]


def recording(count, length_s=20):
    audio = np.zeros(count * length_s * SAMPLE_RATE, np.float32)
    regions = []
    for i in range(count):
        audio[i * length_s * SAMPLE_RATE] = i
        regions.append((i * length_s + (0.2 if i else 0), (i + 1) * length_s - 0.4 - (i % 3)))
    return audio, regions


def test_chunks_cover_all_speech_without_overlap():
    audio = np.random.default_rng(0).normal(size=200 * SAMPLE_RATE).astype(np.float32)
    speech = [(1, 5), (6, 9), (30, 110), (111, 112), (199, 200)]
    chunks = make_chunks(audio, speech)
    assert all(0 < b - a <= MAX_CHUNK_S * SAMPLE_RATE for a, b in chunks)
    assert all(x[1] <= y[0] for x, y in zip(chunks, chunks[1:]))
    covered = np.zeros(len(audio), bool)
    for a, b in chunks:
        covered[a:b] = True
    for a, b in speech:
        assert covered[a * SAMPLE_RATE:b * SAMPLE_RATE].all()
    assert not covered[15 * SAMPLE_RATE:25 * SAMPLE_RATE].any()


def test_long_speech_is_cut_in_the_quiet_part():
    audio = np.ones(40 * SAMPLE_RATE, np.float32)
    audio[int(20 * SAMPLE_RATE):int(20.3 * SAMPLE_RATE)] = 0
    assert 20 <= make_chunks(audio, [(0, 40)])[0][1] / SAMPLE_RATE <= 20.3


def test_unknown_speech_regions_mean_everything():
    assert make_chunks(np.zeros(SAMPLE_RATE * 3, np.float32), None) == [(0, SAMPLE_RATE * 3)]


@pytest.mark.parametrize("text,expected", [
    ("le " * 40, True), ("jaj " + "nagyon kíváncsi " * 6, True), ("hahahahahahahahahaha", True),
    ("Jó, várjál, akkor addig elmondom, hogy mi az. " * 3, True),
    ("nem nem nem nem nem", False),
    ("igen, igen, igen, persze", False), ("Nem, nem, ez nem az, amit nem szeretnék.", False),
    ("", False)])
def test_loops_are_recognised(text, expected):
    assert looks_looped(text) is expected


def test_token_times_follow_the_attention():
    attention = np.full((3, 12), 0.01)
    attention[0, 0:3] = attention[1, 3:9] = attention[2, 9:12] = 1
    first, last = token_frames(attention)
    assert first.tolist() == [0, 3, 9] and last.tolist() == [2, 8, 11]


def test_results_are_in_order_with_recording_times():
    audio, regions = recording(20)
    progress = []
    out = Fake().transcribe(audio, SAMPLE_RATE, AsrOptions(speech_regions=regions, on_progress=progress.append))
    assert [s.text for s in out] == [f"w{i}." for i in range(20)]
    assert out[7].start == pytest.approx(7 * 20 + 0.5, abs=0.01) and out[7].words[0]["start"] == out[7].start
    assert out[0].language == "hu" and progress[-1] == 100 and progress == sorted(progress)


def test_little_gpu_memory_means_smaller_batches_not_lost_text():
    audio, regions = recording(9)
    fake = Fake(fail_above=2)
    assert len(fake.transcribe(audio, SAMPLE_RATE, AsrOptions(speech_regions=regions))) == 9
    assert max(b[0] for b in fake.batches) == 2


def test_cancel_and_languages():
    audio, regions = recording(2)
    token = CancelToken()
    token.cancel()
    with pytest.raises(RuntimeError, match="(?i)cancelled"):
        Fake().transcribe(audio, SAMPLE_RATE, AsrOptions(speech_regions=regions), token)
    with pytest.raises(EngineRuntimeError, match="does not know"):
        Fake().transcribe(audio, SAMPLE_RATE, AsrOptions(language="ja"))
    fake = Fake()
    fake.transcribe(audio, SAMPLE_RATE, AsrOptions(task="translate"))
    assert fake.batches[0][1:] == ("hu", "en")


def test_segments_end_at_sentences_pauses_and_length():
    def word(text, start, end):
        return {"text": text, "start": start, "end": end, "confidence": 0.5}
    out = segments_from_words([word("Jó", 0, 1), word("napot.", 1, 2), word("Hát", 2, 3), word("igen", 5, 6)], "hu")
    assert [s.text for s in out] == ["Jó napot.", "Hát", "igen"] and out[0].confidence == 0.5
    assert max(s.end - s.start for s in segments_from_words([word("a", i, i + 1) for i in range(40)], "hu")) <= 12


def test_languages_match_the_registered_engine():
    assert len(canary.LANGUAGES) == 25 and "hu" in canary.LANGUAGES


def test_a_looping_piece_is_cut_and_keeps_its_times():
    class Looping(CanaryAsrEngine):
        _model = Model()

        def __init__(self): pass

        def _text(self, samples):
            return "le " * 40 if samples > 12 * SAMPLE_RATE else "rendes"

        def _timed_words(self, piece, written):
            return [{"text": self._text(len(piece)), "start": 0.0, "end": 1.0, "confidence": 1.0}]

    words = Looping()._run_batch([np.ones(20 * SAMPLE_RATE, np.float32)], "hu", "hu")[0]
    assert [w["text"] for w in words] == ["rendes"] * len(words) and len(words) >= 2
    assert words[-1]["start"] > 8 and [w["start"] for w in words] == sorted(w["start"] for w in words)
