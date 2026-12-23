"""Does the built folder have everything? Runs with the files of the folder only.

Started by tools/build.py. Goes through every step on artificial sound: reading
files, finding speech, speech recognition, speakers, saving a Word document.
"""
import sys
from pathlib import Path

app = Path(sys.argv[1])
sys.path[:] = [str(app / p) for p in ("runtime/python311.zip", "runtime/DLLs", "runtime/packages", "app")]

import os
import tempfile

os.environ["QT_QPA_PLATFORM"] = "windows"
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="vibevoice_check_")
import numpy as np
import soundfile
import sounddevice
from PySide6.QtWidgets import QApplication

import vibevoice.main as start
from vibevoice.native.runtime import missing_files
from vibevoice.pipeline.engine_pool import engine_pool
from vibevoice.pipeline.pipeline import Pipeline
from vibevoice.pipeline.types import AsrOptions
from vibevoice.transcript import FORMATS, render
from vibevoice.utils.media import load_audio

qt = QApplication([])
start.load_stylesheet(qt)
from vibevoice.ui.main_window import MainWindow

MainWindow()
assert not missing_files(), missing_files()
sounddevice.query_devices()
rng = np.random.default_rng(0)
t = np.arange(25 * 44100) / 44100
voice = sum(np.sin(2 * np.pi * 130 * k * t + 3 * np.sin(2 * np.pi * 3 * t)) / k for k in range(1, 20))
sound = voice * (np.sin(2 * np.pi * 2 * t) > -0.3) * 0.1 + rng.normal(size=len(t)) * 0.002
path = os.path.join(os.environ["APPDATA"], "a.flac")
soundfile.write(path, sound, 44100)
engines = [getattr(engine_pool, f"get_{name}")("whisper_diarization") for name in ("vad", "asr", "alignment", "speaker")]
assert engines[3][1] == "pyannote", engine_pool.get_fallback_error("whisper_diarization", "speaker")
result = Pipeline(*(e for e, _ in engines)).process_file(
    audio=load_audio(path), sample_rate=16000, options=AsrOptions(language="hu"), source_file="a.flac")
from vibevoice.native import speakers
speakers.diarize(load_audio(path), *engines[3][0]._models)      # also when no word was found
for name, *_ in FORMATS:
    render(name, "a", [{"start": 0.0, "end": 1.0, "text": "szöveg", "speaker": "Speaker 1", "words": []}])
print("The application folder works:", len(result.segments), "segments from artificial sound", flush=True)
os._exit(0)
