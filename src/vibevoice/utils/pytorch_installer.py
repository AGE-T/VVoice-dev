"""
VibeVoice Studio — PyTorch Auto-Installer

The user must NEVER install anything manually. If the installed PyTorch CUDA
build doesn't match the GPU, this module (called from main.py startup)
auto-installs the correct build with a progress dialog.
"""
from __future__ import annotations
import subprocess, shutil, sys
from typing import Optional


def is_nvidia_gpu_present() -> Optional[str]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().split("\n")[0].strip()
    except Exception:
        pass
    return None


def is_blackwell_gpu(gpu_name: str) -> bool:
    name = gpu_name.upper()
    if "RTX 50" in name:
        return True
    for tag in ["GB200", "GB202", "GB203", "GB205", "GB206", "GB207", "B100", "B200"]:
        if tag in name:
            return True
    return False


def get_recommended_cuda_index(gpu_name: str) -> str:
    if is_blackwell_gpu(gpu_name):
        return "https://download.pytorch.org/whl/cu128"
    return "https://download.pytorch.org/whl/cu121"


def torch_cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def needs_pytorch_reinstall() -> tuple[bool, str, str]:
    if torch_cuda_available():
        return (False, "", "")
    gpu_name = is_nvidia_gpu_present()
    if not gpu_name:
        return (False, "", "")
    return (True, gpu_name, get_recommended_cuda_index(gpu_name))


def reinstall_pytorch(index_url: str, on_progress=None) -> bool:
    python_exe = sys.executable
    cmd = [python_exe, "-m", "pip", "install", "--upgrade", "--force-reinstall",
           "--no-cache-dir", "torch", "--index-url", index_url]
    if on_progress:
        on_progress("Installing correct PyTorch build...")
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, universal_newlines=True)
        for line in process.stdout:
            line = line.strip()
            if line and on_progress:
                on_progress(line)
        process.wait()
        return process.returncode == 0
    except Exception as e:
        if on_progress:
            on_progress(f"Error: {e}")
        return False


def reinstall_bitsandbytes(on_progress=None) -> bool:
    if on_progress:
        on_progress("Upgrading bitsandbytes...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--upgrade",
             "bitsandbytes", "--only-binary", ":all:"],
            capture_output=True, text=True, timeout=300)
        return result.returncode == 0
    except Exception:
        return False


def ensure_correct_pytorch(on_progress=None) -> bool:
    """Main entry point: check if PyTorch needs reinstalling and do it."""
    if torch_cuda_available():
        return True

    needs, gpu_name, index_url = needs_pytorch_reinstall()
    if not needs:
        return True  # No NVIDIA GPU → gpu.py will raise NoGpuError

    if on_progress:
        on_progress(f"Detected NVIDIA GPU: {gpu_name}")
        on_progress("CUDA is not available — installing correct PyTorch build...")

    success = reinstall_pytorch(index_url, on_progress)

    if success:
        if is_blackwell_gpu(gpu_name):
            reinstall_bitsandbytes(on_progress)
        if torch_cuda_available():
            if on_progress:
                on_progress("CUDA is now available!")
            return True
        else:
            if on_progress:
                on_progress("PyTorch reinstalled but CUDA still unavailable in this process.")
                on_progress("A restart is needed to pick up the new build.")
            return False
    return False
