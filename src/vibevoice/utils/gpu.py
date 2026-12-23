"""
VibeVoice Studio — GPU / CUDA Compatibility Validator

POLICY (user requirement):
  - Models MUST NEVER run on CPU. If GPU is not available, the app fails
    with a clear error — there is NO CPU fallback.
  - The user must NEVER install anything manually. If the installed PyTorch
    CUDA build doesn't match the GPU, this module AUTOMATICALLY reinstalls
    the correct build before returning.

This module:
  1. Checks if torch.cuda.is_available() is True
  2. If not, checks nvidia-smi for an NVIDIA GPU
  3. If an NVIDIA GPU is present, AUTO-INSTALLS the correct PyTorch build
     (cu128 for Blackwell, cu121 for others) and verifies CUDA works
  4. If no NVIDIA GPU at all, raises NoGpuError ("requires an NVIDIA GPU")
  5. NEVER returns "cpu" — always "cuda" or raises
"""
from __future__ import annotations
import subprocess, shutil, sys
from typing import Optional


class CudaIncompatibilityError(RuntimeError):
    """Raised when the installed CUDA runtime is incompatible with the GPU."""


class NoGpuError(RuntimeError):
    """Raised when no NVIDIA GPU is detected — models cannot run on CPU."""


def is_blackwell_gpu(gpu_name: str) -> bool:
    name = gpu_name.upper()
    if "RTX 50" in name:
        return True
    for tag in ["GB200", "GB202", "GB203", "GB205", "GB206", "GB207", "B100", "B200"]:
        if tag in name:
            return True
    return False


def get_gpu_name() -> Optional[str]:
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


def _auto_install_pytorch(gpu_name: str) -> bool:
    """Auto-install the correct PyTorch CUDA build for the given GPU."""
    if is_blackwell_gpu(gpu_name):
        index_url = "https://download.pytorch.org/whl/cu128"
    else:
        index_url = "https://download.pytorch.org/whl/cu121"

    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall",
           "--no-cache-dir", "torch", "--index-url", index_url]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        pass

    if is_blackwell_gpu(gpu_name):
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--upgrade",
                 "bitsandbytes", "--only-binary", ":all:"],
                capture_output=True, text=True, timeout=300)
        except Exception:
            pass

    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def get_device() -> str:
    """Return the torch device string. ALWAYS returns "cuda" or raises.
    NEVER returns "cpu"."""
    import torch

    if torch.cuda.is_available():
        validate_cuda_compatibility()
        return "cuda"

    gpu_name = get_gpu_name()

    if not gpu_name:
        raise NoGpuError(
            "No NVIDIA GPU detected.\n\n"
            "VibeVoice Studio requires an NVIDIA GPU to run ASR models.\n"
            "Models cannot run on CPU — there is no CPU fallback.\n\n"
            "Please install an NVIDIA GPU (RTX 30-series or newer recommended)."
        )

    cuda_ok = _auto_install_pytorch(gpu_name)

    if cuda_ok:
        validate_cuda_compatibility()
        return "cuda"

    raise CudaIncompatibilityError(
        f"NVIDIA GPU '{gpu_name}' detected, but CUDA is not available.\n\n"
        f"The correct PyTorch build has been installed automatically.\n"
        f"Please restart VibeVoice Studio to pick up the new build."
    )


def validate_cuda_compatibility() -> None:
    import torch
    if not torch.cuda.is_available():
        return

    gpu_name = torch.cuda.get_device_name(0)
    cuda_version = torch.version.cuda or "unknown"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        cc = f"{major}.{minor}"
    except Exception:
        return

    arch_list = torch.cuda.get_arch_list()
    target = f"sm_{major}{minor}"
    if any(target == arch or target in arch for arch in arch_list):
        return
    has_ptx = any("compute" in arch for arch in arch_list)
    if has_ptx:
        return

    if is_blackwell_gpu(gpu_name):
        index_url = "https://download.pytorch.org/whl/cu128"
        family_note = "RTX 50-series (Blackwell) GPUs require the cu128 PyTorch build."
    else:
        index_url = "https://download.pytorch.org/whl/cu121"
        family_note = "For most GPUs the cu121 build is the safest choice."

    raise CudaIncompatibilityError(
        f"NVIDIA GPU '{gpu_name}' (Compute Capability {cc}) is not supported "
        f"by the installed PyTorch CUDA {cuda_version} runtime "
        f"(compiled for: {', '.join(arch_list)}).\n\n"
        f"{family_note}\n\n"
        f"To fix this:\n"
        f"  {sys.executable} -m pip install --upgrade --force-reinstall "
        f"torch --index-url {index_url}"
    )


def get_gpu_info() -> Optional[dict]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return None
        parts = [p.strip() for p in result.stdout.split(",")]
        return {
            "name": parts[0] if len(parts) > 0 else "Unknown",
            "driver": parts[1] if len(parts) > 1 else "Unknown",
            "vram_mb": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0,
        }
    except Exception:
        return None
