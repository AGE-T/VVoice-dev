import io
import json

import pytest

from vibevoice import transcript as tr

SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "Jó reggelt!", "speaker": "Speaker 1", "words": [{"word": "Jó"}]},
    {"start": 2.0, "end": 5.0, "text": "Hogy van?", "speaker": "Speaker 1"},
    {"start": 3725.5, "end": 3726.0, "text": "Jól, <köszönöm>.", "speaker": "Speaker 2"},
]


def test_what_one_speaker_says_is_one_paragraph():
    assert [p["text"] for p in tr.paragraphs(SEGMENTS)] == ["Jó reggelt! Hogy van?", "Jól, <köszönöm>."]
    assert tr.to_text(SEGMENTS, times=True).splitlines()[-2] == "Speaker 2 [1:02:05]"
    assert "&lt;köszönöm&gt;" in tr.to_html(SEGMENTS)


def test_a_long_monologue_is_split_and_keeps_all_words():
    long = [{"start": i, "end": i + 1, "text": f"Ez a {i}. mondat vége.", "speaker": "A"} for i in range(200)]
    parts = tr.paragraphs(long)
    assert len(parts) > 3 and " ".join(p["text"] for p in parts) == " ".join(s["text"] for s in long)
    assert [p["new_speaker"] for p in parts] == [True] + [False] * (len(parts) - 1)


def test_the_same_name_joins_two_speakers():
    named = tr.with_names(SEGMENTS, {"Speaker 1": "Anna", "Speaker 2": "Anna"})
    assert tr.speakers(named) == {"Anna": 5.5} and len(tr.paragraphs(named)) == 1
    assert SEGMENTS[0]["speaker"] == "Speaker 1"      # the original stays


@pytest.mark.parametrize("fmt", [f[0] for f in tr.FORMATS])
@pytest.mark.parametrize("speaker", [True, False])
def test_every_format(fmt, speaker):
    data = tr.render(fmt, "Interjú", SEGMENTS, speaker, True)
    if fmt == "docx":
        from docx import Document
        text = "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    else:
        text = data.decode("utf-8-sig")
    assert "Jó reggelt!" in text and "köszönöm" in text
    assert ("Speaker 2" in text) == (speaker or fmt == "json")
    if fmt == "srt":
        assert "01:02:05,500 --> 01:02:06,000" in text
    if fmt == "json":
        assert json.loads(text)["segments"] == SEGMENTS
