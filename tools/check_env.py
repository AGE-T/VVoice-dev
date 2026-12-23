"""Install what is missing from the running Python environment.

Only looks the packages up (nothing is imported), so a complete environment
is checked in about a second. `--check` reports without installing.
"""
import importlib.metadata
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("PySide6.QtSvg", "torch", "torchaudio", "transformers", "accelerate",
           "pyannote.audio", "huggingface_hub",
           "librosa", "soundfile", "sounddevice", "numpy", "psutil", "docx")

TRANSFORMERS = (5, 27)


def version(package: str) -> tuple[int, ...]:
    return tuple(int(p) for p in importlib.metadata.version(package).split(".")[:2])


def missing() -> list[str]:
    def found(name: str) -> bool:
        parent = name.partition(".")[0]
        if importlib.util.find_spec(parent) is None:
            return False
        # Look for the submodule on disk; find_spec would import the parent.
        if "." not in name:
            return True
        child = name.partition(".")[2]
        return any(list(Path(p).glob(child + "*"))
                   for p in importlib.util.find_spec(parent).submodule_search_locations or [])
    lost = [m for m in MODULES if not found(m)]
    if "transformers" not in lost and version("transformers") < TRANSFORMERS:
        lost.append("transformers")          # present, but too old for Canary
    return lost


def pip(*args: str) -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "install", *args]).returncode == 0


def main() -> int:
    lost = missing()
    if not lost:
        return 0
    print("[VibeVoice] Missing:", ", ".join(lost))
    if "--check" in sys.argv:
        return 1
    if {"torch", "torchaudio"} & set(lost):
        if not shutil.which("nvidia-smi"):
            print("[VibeVoice] No NVIDIA graphics card (or driver) was found; it is required.")
            return 1
        sys.path.insert(0, str(ROOT / "src"))
        from vibevoice.utils.pytorch_installer import get_recommended_cuda_index, is_nvidia_gpu_present
        index = get_recommended_cuda_index(is_nvidia_gpu_present() or "")
        print("[VibeVoice] Installing PyTorch (several GB)...")
        if not pip("torch", "torchaudio", "--index-url", index):
            return 1
    print("[VibeVoice] Installing the other packages...")
    if not pip("-r", str(ROOT / "requirements.txt")):
        return 1
    lost = missing()
    if lost:
        print("[VibeVoice] Still missing:", ", ".join(lost))
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
