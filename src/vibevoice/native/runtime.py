"""Opens the model files in ONNX Runtime."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

GPU = "DmlExecutionProvider"
CPU = "CPUExecutionProvider"
FOLDER = "vibevoice-models"
# One file of each model; all of them are made by tools/convert_models.py.
FILES = ("canary/encoder.onnx", "canary/encoder.onnx.data", "canary/decoder.onnx",
         "canary/decoder.onnx.data", "canary/tokenizer.json", "canary/mel.npy",
         "speakers/segmentation.onnx", "speakers/embedding.onnx", "speakers/mel.npy",
         "silero_vad.onnx")


def app_folder() -> Path:
    """Where the program is: the folder of the exe, or of the project."""
    return Path(__file__).resolve().parents[3]


def models_folder() -> Path:
    return Path(os.environ.get("VIBEVOICE_MODELS") or app_folder() / FOLDER)


def missing_files() -> list[str]:
    return [name for name in FILES if not (models_folder() / name).is_file()]


def has_gpu() -> bool:
    import onnxruntime as rt
    return GPU in rt.get_available_providers()


def graphics_cards() -> list[str]:
    """The names Windows gives to the cards that have a display or could have."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class Device(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("DeviceName", wintypes.WCHAR * 32),
                    ("DeviceString", wintypes.WCHAR * 128), ("StateFlags", wintypes.DWORD),
                    ("DeviceID", wintypes.WCHAR * 128), ("DeviceKey", wintypes.WCHAR * 128)]

    names, device = [], Device(cb=ctypes.sizeof(Device))
    while ctypes.windll.user32.EnumDisplayDevicesW(None, len(names), ctypes.byref(device), 0):
        names.append(device.DeviceString)
    return list(dict.fromkeys(names))


def open_model(name: str, gpu: bool = True, **sizes: int):
    """A session. On the graphics card every size of the inputs has to be fixed:
    then the whole network is one step for the card instead of hundreds."""
    import onnxruntime as rt
    path = models_folder() / name
    if not path.is_file():
        raise FileNotFoundError(f"A model file is missing: {path}. Install the application again.")
    options = rt.SessionOptions()
    options.log_severity_level = 3
    for size, value in sizes.items():
        options.add_free_dimension_override_by_name(size, value)
    if gpu and has_gpu():
        options.enable_mem_pattern = False               # DirectML needs it off
        options.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL
        # A laptop may have two: the fast one, not the first one.
        card = {"performance_preference": "high_performance", "device_filter": "gpu"}
        try:
            return rt.InferenceSession(str(path), options, providers=[(GPU, card), CPU])
        except Exception as e:
            logger.warning("%s does not run on the graphics card: %s", name, e)
    return rt.InferenceSession(str(path), options, providers=[CPU])


def device_of(session) -> str:
    return "dml" if GPU in session.get_providers() else "cpu"


def frames(audio: np.ndarray, size: int, step: int) -> np.ndarray:
    """Overlapping pieces of the sound, without copying it."""
    return np.lib.stride_tricks.sliding_window_view(audio, size)[::step]
