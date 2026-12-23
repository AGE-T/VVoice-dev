"""Which files can be opened, and reading their sound."""
from __future__ import annotations

from pathlib import Path

import numpy as np

AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a", ".opus", ".wma"}
VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv"}
ALL_SUPPORTED_FORMATS = AUDIO | VIDEO
RATE = 16000


def is_supported_file(path: str) -> bool:
    return Path(path).suffix.lower() in ALL_SUPPORTED_FORMATS


def load_audio(path: str) -> np.ndarray:
    """The sound of a recording or video: one channel, 16 kHz, full volume."""
    import soundfile as sf
    try:
        audio = _read_with_soundfile(path)
    except sf.LibsndfileError:
        audio = _read_with_qt(path)
    if not len(audio):
        raise ValueError("There is no sound in this file.")
    loudest = np.abs(audio).max()
    return audio / loudest if loudest > 0 else audio


def _read_with_soundfile(path: str) -> np.ndarray:
    import soundfile as sf
    import soxr
    parts = []
    with sf.SoundFile(path) as f:
        change = soxr.ResampleStream(f.samplerate, RATE, 1, dtype="float32") if f.samplerate != RATE else None
        for block in f.blocks(f.samplerate * 30, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            parts.append(change.resample_chunk(mono) if change else mono)
        if change:
            parts.append(change.resample_chunk(np.zeros(0, np.float32), last=True))
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def _read_with_qt(path: str) -> np.ndarray:
    """Videos and AAC/WMA sound, with the FFmpeg libraries that come with Qt."""
    from PySide6.QtCore import QEventLoop, Qt, QUrl
    from PySide6.QtMultimedia import QAudioDecoder, QAudioFormat
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    wanted = QAudioFormat()
    wanted.setSampleRate(RATE)
    wanted.setChannelCount(1)
    wanted.setSampleFormat(QAudioFormat.Float)
    decoder, loop = QAudioDecoder(), QEventLoop()
    parts: list[np.ndarray] = []
    errors: list[str] = []

    def ready() -> None:
        while decoder.bufferAvailable():
            parts.append(np.frombuffer(decoder.read().constData(), np.float32).copy())

    def failed(*_) -> None:
        errors.append(decoder.errorString())
        loop.quit()

    # This runs in a worker thread: everything has to stay in it.
    decoder.bufferReady.connect(ready, Qt.DirectConnection)
    decoder.finished.connect(loop.quit, Qt.DirectConnection)
    decoder.error.connect(failed, Qt.QueuedConnection)
    decoder.setAudioFormat(wanted)
    decoder.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
    decoder.start()
    loop.exec()
    decoder.stop()
    if errors and not parts:
        raise ValueError(f"This file cannot be read: {errors[0]}")
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)
