"""
VibeVoice Studio — System Information Utilities
"""
from __future__ import annotations
import sys, platform, shutil, subprocess
from typing import Optional


def get_python_version() -> str:
    return sys.version.split()[0]

def get_app_version() -> str:
    return "1.0.0"

def get_cpu_info() -> dict:
    info = {"name": "Unknown", "cores": 0, "threads": 0}
    try:
        import multiprocessing
        info["cores"] = multiprocessing.cpu_count()
        info["threads"] = info["cores"]
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            result = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
                if len(lines) > 1:
                    info["name"] = lines[1]
        except Exception:
            pass
    return info

def get_ram_info() -> dict:
    info = {"total_gb": 0.0, "used_gb": 0.0, "percent": 0.0}
    try:
        import psutil
        mem = psutil.virtual_memory()
        info["total_gb"] = mem.total / (1024**3)
        info["used_gb"] = mem.used / (1024**3)
        info["percent"] = mem.percent
    except ImportError:
        if sys.platform == "win32":
            try:
                result = subprocess.run(["wmic", "OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory"], capture_output=True, text=True, timeout=5)
                if result.returncode == 0:
                    lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
                    if len(lines) > 1:
                        parts = lines[1].split()
                        if len(parts) >= 2:
                            total_kb = int(parts[0])
                            free_kb = int(parts[1])
                            info["total_gb"] = total_kb / (1024**2)
                            info["used_gb"] = (total_kb - free_kb) / (1024**2)
                            info["percent"] = (1 - free_kb / total_kb) * 100 if total_kb > 0 else 0
            except Exception:
                pass
    return info

def get_disk_info(path: str = ".") -> dict:
    info = {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "percent": 0.0}
    try:
        total, used, free = shutil.disk_usage(path)
        info["total_gb"] = total / (1024**3)
        info["used_gb"] = used / (1024**3)
        info["free_gb"] = free / (1024**3)
        info["percent"] = (used / total * 100) if total > 0 else 0
    except Exception:
        pass
    return info

def get_pytorch_info() -> dict:
    info = {"version": "Not installed", "cuda_version": None, "cuda_available": False}
    try:
        import torch
        info["version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = props.total_mem / (1024**3)
            info["compute_capability"] = f"{props.major}.{props.minor}"
            try:
                info["vram_used_gb"] = torch.cuda.memory_allocated(0) / (1024**3)
            except Exception:
                pass
    except Exception:
        pass
    return info

def get_transformers_version() -> str:
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return "Not installed"

def get_bitsandbytes_version() -> str:
    try:
        import bitsandbytes
        return bitsandbytes.__version__
    except Exception:
        return "Not installed"

def get_system_summary() -> dict:
    pytorch = get_pytorch_info()
    return {
        "python_version": get_python_version(), "app_version": get_app_version(),
        "platform": platform.platform(), "cpu": get_cpu_info(), "ram": get_ram_info(),
        "pytorch": pytorch, "transformers": get_transformers_version(),
        "bitsandbytes": get_bitsandbytes_version(),
        "gpu_name": pytorch.get("gpu_name", "N/A"),
        "cuda_available": pytorch.get("cuda_available", False),
        "cuda_version": pytorch.get("cuda_version", "N/A"),
        "vram_total_gb": pytorch.get("vram_total_gb", 0),
        "vram_used_gb": pytorch.get("vram_used_gb", 0),
        "compute_capability": pytorch.get("compute_capability", "N/A"),
    }
