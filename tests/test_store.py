import json

import pytest

from vibevoice.store import history, settings_store
from vibevoice.store.json_file import load_json, save_json


def entry(i="1"):
    return history.HistoryEntry(i, 1.0, "a.mp3", "", "m", "m", "hu", "transcribe", "szöveg")


@pytest.fixture
def files(tmp_path, monkeypatch):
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


def test_old_threshold_default_is_replaced(files):
    f = files / "app_settings.json"
    f.write_text('{"default_compression_ratio_threshold": 1.35, "default_beam_size": 2}', encoding="utf-8")
    s = settings_store.SettingsStore()
    assert s.get("default_compression_ratio_threshold") == 2.4 and s.get("default_beam_size") == 2


def test_old_context_switch_is_turned_on_once(files):
    f = files / "app_settings.json"
    f.write_text('{"default_condition_on_prev_tokens": false}', encoding="utf-8")
    s = settings_store.SettingsStore()
    assert s.get("default_condition_on_prev_tokens") is True
    s.set("default_condition_on_prev_tokens", False)   # a choice made now is kept
    assert settings_store.SettingsStore().get_all()["default_condition_on_prev_tokens"] is False


def test_context_is_on_by_default_everywhere():
    from vibevoice.pipeline.types import AsrOptions
    assert AsrOptions().condition_on_prev_tokens is True
    assert settings_store._DEFAULTS["default_condition_on_prev_tokens"] is True
