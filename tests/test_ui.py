from types import SimpleNamespace
import sys
import time
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from vibevoice.pipeline.types import TranscriptSegment
from vibevoice.ui.pages import live_page as lp


def test_every_page_opens(window):
    for key, page in window._pages.items():
        window._navigate(key)
        page.refresh()
        assert window.stack.currentWidget() is page


# ---- Live: capture --------------------------------------------------------
def capture(monkeypatch, blocks, **kwargs):
    """Run the capture worker on `blocks`; returns [(chunk, start time)]."""
    class Stream:
        def __init__(self, callback, **_): self.cb = callback
        def __enter__(self):
            for b in blocks:
                self.cb(b.reshape(-1, 1), len(b), None, None)
            worker.stop()
        def __exit__(self, *_): pass
    sd = ModuleType("sounddevice")
    sd.InputStream, sd.sleep, sd.CallbackStop = Stream, lambda ms: None, RuntimeError
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    worker, out = lp.LiveCaptureWorker(**kwargs), []
    worker.chunk_ready.connect(lambda c, t: out.append((c, t)), Qt.DirectConnection)
    worker.run()
    return out


def test_chunk_times_match_the_recording(qapp, monkeypatch):
    blip, talk = np.full(1024, .3, np.float32), np.full(16000, .3, np.float32)
    quiet = np.zeros(16000, np.float32)
    signal = np.concatenate([blip, quiet, quiet, quiet, talk, quiet, quiet, talk, quiet])
    blocks = [signal[i:i + 1024] for i in range(0, len(signal), 1024)]
    out = capture(monkeypatch, blocks)
    assert len(out) == 2                       # the blip is discarded ...
    for chunk, start in out:                   # ... without shifting the rest
        i = round(start * 16000)
        assert np.array_equal(chunk, signal[i:i + len(chunk)])


def test_audio_for_diarization_keeps_the_gaps():
    a = lp.LiveTranscribeWorker._assemble_audio([(0.0, np.ones(16000)), (3.0, np.ones(8000))])
    assert len(a) == 56000 and a[:16000].all() and not a[16000:48000].any() and a[48000:].all()


# ---- Live: transcription --------------------------------------------------
@pytest.fixture
def engines(monkeypatch):
    from vibevoice.pipeline.engine_pool import engine_pool
    unloaded = []

    class Engine:
        info = SimpleNamespace(name="x")
        def unload(self): unloaded.append(self)
        def detect(self, audio, sr, cancel): return [(0.0, len(audio) / sr)]
        def transcribe(self, audio, sr, options, cancel):
            if options.speech_regions is not None:          # the pass after Stop
                return [TranscriptSegment(f"Precise {len(audio) / sr:.0f} s.", 0.0, 0.5)]
            return [TranscriptSegment("Igen.", 0.0, 0.5)]   # no confidence
        def diarize(self, segments, audio, sr, cancel):
            for s in segments: s.speaker = "Speaker 1"
    e = Engine()
    for name, impl in (("vad", "silero"), ("asr", "x"), ("alignment", "x"), ("speaker", "pyannote")):
        monkeypatch.setattr(engine_pool, f"get_{name}", lambda *a, _i=impl, **k: (e, _i))
    return unloaded


def finished(**settings):
    w, final = lp.LiveTranscribeWorker(), []
    for name, value in settings.items(): setattr(w, name, value)
    w.segments_final.connect(final.extend)
    w.add_chunk(np.zeros(16000, np.float32), 7.0)
    w.finalize()
    w.model_ready.connect(w.stop, Qt.DirectConnection)
    w.run()
    return [(s["text"], s["start"], s["speaker"]) for s in final]


def test_the_text_after_stop_is_made_from_the_whole_recording(qapp, engines, tmp_path):
    import soundfile as sf
    assert finished() == [("Precise 8 s.", 0.0, "Speaker 1")]
    sf.write(tmp_path / "a.wav", np.zeros(16000 * 9, np.float32), 16000)
    assert finished(recording_path=str(tmp_path / "a.wav")) == [("Precise 9 s.", 0.0, "Speaker 1")]
    assert engines == []                       # the shared engines stay loaded


def test_the_live_text_stays_when_the_second_pass_fails(qapp, engines, monkeypatch):
    from vibevoice.pipeline.pipeline import Pipeline
    live = [("Igen.", 7.0, "Speaker 1")]
    assert finished(quick=True) == live            # the application is closing
    def fail(*a, **k): raise RuntimeError("out of memory")
    monkeypatch.setattr(Pipeline, "process_file", fail)
    assert finished() == live


@pytest.fixture
def live(window, monkeypatch, tmp_path):
    page = window._pages["live"]
    monkeypatch.setattr(page, "_recording_dir", lambda *a: str(tmp_path))
    monkeypatch.setattr(lp.LiveCaptureWorker, "run", lambda self: open(self._wav_output_path, "wb").close())
    return page


def pump(qapp, until, seconds=5):
    end = time.time() + seconds
    while not until() and time.time() < end:
        qapp.processEvents()
        time.sleep(.01)
    assert until()


def record(qapp, live):
    live._on_start()
    pump(qapp, lambda: live._capture_worker.isFinished())
    live._transcribe_worker.add_chunk(np.zeros(16000, np.float32), 0.0)


def test_minimising_or_changing_page_keeps_recording(qapp, window, live, engines):
    window.show()
    window._navigate("live")
    record(qapp, live)
    window.showMinimized(); qapp.processEvents()
    window.showNormal(); window._navigate("history"); qapp.processEvents()
    assert live._is_recording
    live._on_stop()
    saved = window._pages["history"].ctx.history_store.get_all()[0]
    assert saved.text == "Precise 1 s." and saved.segments[0]["speaker"] == "Speaker 1"
    assert saved.file_path.endswith(".wav")


def test_audio_is_deleted_when_saving_is_off(qapp, live, engines, tmp_path, monkeypatch):
    live.ctx.settings.set("live_save_audio", False)
    try:
        record(qapp, live)
        live._on_stop()
    finally:
        live.ctx.settings.set("live_save_audio", True)
    assert list(tmp_path.glob("*.wav")) == []


def test_recordings_are_not_kept_in_temp(tmp_path):
    import tempfile
    assert not lp.LivePage._recording_dir(True, "").startswith(tempfile.gettempdir())
    assert lp.LivePage._recording_dir(True, str(tmp_path)) == str(tmp_path)


def test_failed_load_returns_to_idle(qapp, live, monkeypatch):
    from vibevoice.pipeline.engine_pool import engine_pool
    def fail(*a, **k): raise RuntimeError("no model")
    monkeypatch.setattr(engine_pool, "get_vad", fail)
    for _ in range(2):                         # and it can be started again
        live._on_start()
        pump(qapp, lambda: not live._is_recording)
        assert live._start_btn.isEnabled() and not live._stop_btn.isEnabled()
        live._transcribe_worker.wait(1000)


def test_closing_saves_the_recording(qapp, window, live, engines, monkeypatch):
    before = len(live.ctx.history_store.get_all())
    window.show()
    record(qapp, live)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
    assert not window.close() and live._is_recording
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    assert window.close()
    assert len(live.ctx.history_store.get_all()) == before + 1


# ---- Files ----------------------------------------------------------------
def test_finished_files_are_not_transcribed_again(window, monkeypatch, tmp_path):
    from vibevoice.ui.pages import transcription_page as tp
    page, runs = window._pages["transcription"], []
    monkeypatch.setattr(tp.PipelineWorker, "start", lambda self: runs.append(self._files))
    a, b = tmp_path / "a" / "x.mp3", tmp_path / "b" / "x.mp3"    # same name
    for f in (a, b):
        f.parent.mkdir(); f.write_bytes(b"")
    page._add_files([str(a), str(b)])
    page._on_start_clicked()
    page._on_pipeline_file_done("x.mp3", "t", [], {})
    page._on_pipeline_file_error("x.mp3", "cancelled")
    page._on_pipeline_all_done()
    assert page.ICON_DONE in page._file_list.item(0).text()
    assert "cancelled" in page._file_list.item(1).text()
    page._on_start_clicked()                   # only the unfinished one
    page._on_pipeline_file_done("x.mp3", "t", [], {})
    page._on_start_clicked()                   # all finished: do all again
    assert runs == [[str(a), str(b)], [str(b)], [str(a), str(b)]]


def test_speaker_limits_do_not_linger(qapp, monkeypatch):
    from vibevoice.ui.pages import pipeline_worker as pw
    speaker = NS(_min_speakers=None, _max_speakers=None)
    for name in ("vad", "asr", "alignment"):
        monkeypatch.setattr(pw.engine_pool, f"get_{name}", lambda *a, **k: (None, "x"))
    monkeypatch.setattr(pw.engine_pool, "get_speaker", lambda *a: (speaker, "pyannote"))
    pw.PipelineWorker([], min_speakers=2, max_speakers=3).run()
    assert (speaker._min_speakers, speaker._max_speakers) == (2, 3)
    pw.PipelineWorker([]).run()
    assert (speaker._min_speakers, speaker._max_speakers) == (None, None)


def test_translation_choice_reaches_the_engine(window, monkeypatch, tmp_path):
    from vibevoice.ui.pages import transcription_page as tp
    page, tasks = window._pages["transcription"], []
    monkeypatch.setattr(tp.PipelineWorker, "start", lambda self: tasks.append(self._advanced_options))
    (tmp_path / "y.mp3").write_bytes(b"")
    page._clear_queue()
    page._add_files([str(tmp_path / "y.mp3")])
    for on in (True, False):
        page._translate_check.setChecked(on)
        page._on_start_clicked()
        page._on_pipeline_all_done()
    assert tasks == [{"task": "translate"}, {"task": "transcribe"}]


def test_offered_languages_are_those_of_the_model():
    from vibevoice.asr.engines.canary.engine import LANGUAGES
    from vibevoice.ui.pages.transcription_page import LANGUAGE_CODES
    assert set(LANGUAGE_CODES) == {"auto", *LANGUAGES}


def test_a_name_given_to_a_speaker_is_kept(window):
    from vibevoice.store.history import HistoryStore
    page, history = window._pages["transcription"], window._pages["history"]
    page._on_pipeline_file_done("names.mp3", "x", [
        {"start": 0.0, "end": 1.0, "text": "Igen.", "speaker": "Speaker 1"}], {})
    page._panel._names["Speaker 1"].setText("Anna")
    page._panel.apply_names()
    assert "Anna" in page._panel.text.toPlainText()
    assert HistoryStore().get_all()[0].speaker_names == {"Speaker 1": "Anna"}   # on disk
    history.refresh()
    history._table.selectRow(0)
    assert "Anna" in history._panel.text.toPlainText()
    history._search.setText("anna")
    assert history._table.rowCount() == 1
    history._search.clear()


def test_saving_a_transcript(window, monkeypatch, tmp_path):
    from vibevoice.ui.widgets import transcript_panel as panel
    page, target = window._pages["transcription"], tmp_path / "out.srt"
    page._on_pipeline_file_done("a.mp3", "x", [
        {"start": 0.0, "end": 1.0, "text": "Igen.", "speaker": None}], {})
    def choose(dialog):
        dialog.format.setCurrentIndex(dialog.format.findData("srt"))
        dialog.accept()
        return True
    monkeypatch.setattr(panel.SaveDialog, "exec", choose)
    monkeypatch.setattr(panel.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    page._panel.save()
    assert target.read_text("utf-8").splitlines()[2] == "Igen."
    assert page.ctx.settings.get("export_format") == "srt"


def test_the_live_choices_reach_the_microphone(qapp, live, engines):
    live._device_combo.addItem("Test microphone", 7)
    live._device_combo.setCurrentIndex(live._device_combo.count() - 1)
    live._room_combo.setCurrentIndex(live._room_combo.findText("Noisy place"))
    live._pace_combo.setCurrentIndex(0)
    record(qapp, live)
    w = live._capture_worker
    live._on_stop()
    assert (w._device, w._silence_threshold, w._pause_duration_ms, w._max_chunk_duration_s) == (7, 0.04, 400, 10)
    assert live.ctx.settings.get("live_silence_threshold") == 0.04


def test_a_missing_microphone_returns_to_idle(qapp, live, engines, monkeypatch):
    monkeypatch.setattr(lp.LiveCaptureWorker, "run", lambda self: self.error.emit("no device"))
    live._on_start()
    pump(qapp, lambda: not live._is_recording)
    assert live._start_btn.isEnabled() and "Connect one" in live._status_label.text()
    live._transcribe_worker.wait(1000)


def test_the_report_of_the_computer_check(window):
    page = window._pages["diagnostics"]
    page._on_checked("Microphone", False, "No microphone found")
    assert "[!!] Microphone: No microphone found" in page._report()


def test_missing_model_files_are_said(window, monkeypatch, tmp_path):
    page = window._pages["transcription"]
    monkeypatch.setenv("VIBEVOICE_MODELS", str(tmp_path))
    page._update_action_state()
    assert "Install it again" in page._hint.text() and not page._hint.isHidden()


def test_only_the_open_page_is_highlighted(window):
    for key in ("live", "history", "settings"):
        window._navigate(key)
    lit = [k for k, b in window.sidebar._buttons.items() if "600" in b._text_label.styleSheet()]
    assert lit == ["settings"]


def test_the_style_works_in_a_folder_with_accents(qapp, tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    from PySide6.QtGui import QFontInfo, QImage
    from PySide6.QtWidgets import QLabel
    from vibevoice import main
    folder = tmp_path / "Tamás űrlap"
    shutil.copytree(Path(main.__file__).parent / "ui", folder / "ui",
                    ignore=shutil.ignore_patterns("*.py", "__pycache__"))
    monkeypatch.setattr(main, "__file__", str(folder / "main.py"))
    try:
        main.load_stylesheet(qapp)
        label = QLabel("x")
        label.setObjectName("pageTitle")
        label.ensurePolished()
        assert label.font().pixelSize() == 26
        assert QFontInfo(label.font()).family() == "Libre Franklin"
        assert not QImage("icons:check.svg").isNull()
        assert not QImage("icons:arrow-down.svg").isNull()
    finally:
        qapp.setStyleSheet("")


def test_the_buttons_are_in_one_row_on_both_pages(window):
    for key in ("transcription", "live"):
        window._navigate(key)
        window.show()
        page = window._pages[key]
        row = [page._start_btn, page._panel.copy_button, page._panel.save_button]
        tops = {b.mapTo(page, b.rect().topLeft()).y() for b in row}
        assert len(tops) == 1 and len({b.height() for b in row}) == 1, key
