"""Reading sound files, finding speech, telling speakers apart: without the models."""
import numpy as np
import pytest
import soundfile as sf

from vibevoice.pipeline.adapters.speaker_engine import PyannoteSpeakerEngine
from vibevoice.pipeline.types import CancelToken, TranscriptSegment
from vibevoice.utils.media import load_audio


def test_sound_is_mono_16_khz_and_full_volume(tmp_path):
    t = np.arange(44100 * 2) / 44100
    tone = 0.25 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "a.wav", np.stack([tone, tone], 1), 44100)
    audio = load_audio(str(tmp_path / "a.wav"))
    assert audio.dtype == np.float32 and abs(len(audio) - 32000) <= 1 and np.abs(audio).max() == 1
    assert np.abs(np.fft.rfft(audio)).argmax() == pytest.approx(880, abs=1)


def test_unreadable_files_are_reported(qapp, tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video" * 100)
    with pytest.raises(ValueError, match="cannot be read"):
        load_audio(str(tmp_path / "bad.mp4"))
    with pytest.raises(FileNotFoundError):
        load_audio(str(tmp_path / "none.mp4"))


@pytest.fixture
def speakers(monkeypatch):
    from vibevoice.native import speakers as sp
    engine, asked = PyannoteSpeakerEngine(), {}
    engine._models = (None, None, None)

    def diarize(audio, *_models, **options):
        asked.update(options)
        return [(0.0, 2.0, 0), (2.5, 5.0, 1), (8.0, 9.0, 0)]
    monkeypatch.setattr(sp, "diarize", diarize)
    engine.asked = asked
    return engine


def test_every_word_gets_the_right_speaker(speakers):
    words = [{"text": w, "start": a, "end": b} for w, a, b in
             [("middle", 0, 1), ("overlap", 1.8, 2.9), ("nearest", 6.9, 7.1), ("other", 3, 4), ("other", 4, 5)]]
    segments = [TranscriptSegment("x", 0, 7.1, words=words), TranscriptSegment("no words", 8.1, 8.5)]
    speakers.diarize(segments, np.zeros(16000 * 9, np.float32), 16000)
    assert [w["speaker"][-1] for w in words] == ["1", "2", "1", "2", "2"]
    assert [s.speaker for s in segments] == ["Speaker 2", "Speaker 1"]
    assert words[0]["text"] == "middle" and words[0]["start"] == 0


def test_speaker_limits_and_cancel_reach_the_work(speakers):
    speakers._min_speakers = speakers._max_speakers = 3
    speakers.diarize([TranscriptSegment("x", 0, 1)], np.zeros(16000, np.float32), 16000)
    assert speakers.asked["at_least"] == speakers.asked["at_most"] == 3
    token = CancelToken()
    token.cancel()
    with pytest.raises(RuntimeError, match="Cancelled"):
        speakers.diarize([TranscriptSegment("x", 0, 1)], np.zeros(16000, np.float32), 16000, token)
