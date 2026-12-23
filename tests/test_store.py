import json

import pytest

from vibevoice.downloaders import huggingface_downloader
from vibevoice.store import history, settings_store
from vibevoice.store.json_file import load_json, save_json


def entry(i="1"):
    return history.HistoryEntry(i, 1.0, "a.mp3", "", "m", "m", "hu", "transcribe", "szöveg")


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_downloader, "_TOKEN_FILE", tmp_path / "hf_token.txt")
    monkeypatch.setattr(history, "_HISTORY_FILE", tmp_path / "history.json")
    monkeypatch.setattr(settings_store, "_SETTINGS_FILE", tmp_path / "app_settings.json")
    return tmp_path


def test_history_round_trip(files):
    history.HistoryStore().add(entry())
    assert history.HistoryStore().get("1").text == "szöveg"


def test_damaged_history_is_kept(files):
    (files / "history.json").write_text('[{"id": "1", "te', encoding="utf-8")
    history.HistoryStore().add(entry("2"))
    kept = list(files.glob("history.damaged-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8").startswith('[{"id": "1"')
    assert len(json.loads((files / "history.json").read_text(encoding="utf-8"))) == 1


def test_failed_save_leaves_the_old_file(tmp_path):
    f = tmp_path / "x.json"
    save_json(f, [1])
    with pytest.raises(TypeError):
        save_json(f, [object()])
    assert load_json(f, None) == [1]


def test_settings_of_the_whisper_engines_are_migrated(files):
    f = files / "app_settings.json"
    f.write_text('{"settings_version": 2, "asr_engine_id": "crisper_whisper", "default_beam_size": 5,'
                 ' "default_language": "ja", "theme": "light", "hf_token": "hf_abc", "default_task": "translate"}', encoding="utf-8")
    s = settings_store.SettingsStore()
    assert s.get("asr_engine_id") is None and s.get("default_beam_size") is None
    assert s.get("default_language") == "auto" and s.get("theme") is None
    assert s.get("default_task") == "translate"
    assert "hf_token" not in s.get_all() and (files / "hf_token.txt").read_text() == "hf_abc"
    s.set("default_language", "hu")
    assert settings_store.SettingsStore().get("default_language") == "hu"
