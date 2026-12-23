"""
VibeVoice Studio — Post-Install Setup Script

Installs pip, all dependencies, the correct CUDA PyTorch build (auto-detected
for the GPU), and downloads the default ASR model. The user NEVER installs
anything manually.

Usage: python\python.exe setup_python.py
"""
import os, sys, subprocess, urllib.request, shutil
from pathlib import Path


def detect_pytorch_cuda_index() -> str:
    """Detect the best PyTorch CUDA index URL based on the GPU.
    RTX 50-series (Blackwell) needs cu128; others use cu121."""
    if not shutil.which("nvidia-smi"):
        return "https://download.pytorch.org/whl/cu121"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return "https://download.pytorch.org/whl/cu121"
        gpu_name = result.stdout.strip().upper()
        if "RTX 50" in gpu_name:
            return "https://download.pytorch.org/whl/cu128"
        for tag in ["GB200", "GB202", "GB203", "GB205", "GB206", "GB207", "B100", "B200"]:
            if tag in gpu_name:
                return "https://download.pytorch.org/whl/cu128"
        return "https://download.pytorch.org/whl/cu121"
    except Exception:
        return "https://download.pytorch.org/whl/cu121"


def main():
    app_dir = Path(__file__).parent.resolve()
    python_exe = app_dir / "python" / "python.exe"
    python_dir = app_dir / "python"

    print(f"[VibeVoice] App directory: {app_dir}")
    print(f"[VibeVoice] Python: {python_exe}")

    if not python_exe.exists():
        print("[VibeVoice] ERROR: Embedded Python not found. Skipping setup.")
        return 1

    # Step 1: Enable site-packages in embeddable Python
    pth_files = list(python_dir.glob("python*._pth"))
    if pth_files:
        import re
        pth = pth_files[0]
        content = pth.read_text(encoding="utf-8")
        content = re.sub(r'^#\s*import\s+site\s*$', 'import site', content, flags=re.M)
        if str(app_dir / "src") not in content:
            content += f"\n{app_dir / 'src'}\n"
        pth.write_text(content, encoding="utf-8")

    # Step 2: Install pip
    pip_exe = python_dir / "Scripts" / "pip.exe"
    if not pip_exe.exists():
        get_pip_url = "https://bootstrap.pypa.io/get-pip.py"
        get_pip_path = python_dir / "get-pip.py"
        try:
            urllib.request.urlretrieve(get_pip_url, str(get_pip_path))
            subprocess.run([str(python_exe), str(get_pip_path), "--no-warn-script-location"],
                           check=True, cwd=str(python_dir))
            get_pip_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"[VibeVoice] Failed to install pip: {e}")
            return 1

    # Step 3: Upgrade pip + disable version-check notice
    subprocess.run([str(python_exe), "-m", "pip", "install", "--upgrade", "pip"], check=True)
    subprocess.run([str(python_exe), "-m", "pip", "config", "set",
                    "global.disable-pip-version-check", "true"], capture_output=True)

    # Step 4: Install all dependencies individually
    packages = [
        ("numpy", "numpy>=1.26.0", True),
        ("psutil", "psutil>=5.9.0", True),
        ("PySide6", "PySide6>=6.6.0,<7.0.0", True),
        ("PySide6-Addons", "PySide6-Addons>=6.6.0", True),  # QtSvg for SVG icon rendering
        ("torch", "torch>=2.2.0", True),
        ("torchaudio", "torchaudio>=2.2.0", False),
        ("transformers", "transformers>=4.40.0", True),
        ("faster_whisper", "faster-whisper>=1.0.0", False),  # V2 ASR engine (CTranslate2)
        ("crisperwhisper", "crisperwhisper[transformers]>=0.1.0", False),  # V2.3 alt ASR engine (optional)
        ("huggingface-hub", "huggingface-hub>=0.23.0", True),
        ("librosa", "librosa>=0.10.0", True),
        ("soundfile", "soundfile>=0.12.0", True),
        ("sounddevice", "sounddevice>=0.4.6", False),  # Live mode microphone capture
        ("accelerate", "accelerate>=1.1.0", True),
        ("bitsandbytes", "bitsandbytes>=0.45.0", False),
        ("sentencepiece", "sentencepiece>=0.2.0", True),
        ("tiktoken", "tiktoken>=0.7.0", True),
        ("tokenizers", "tokenizers>=0.19.0", True),
        ("safetensors", "safetensors>=0.4.0", True),
        ("pyannote.audio", "pyannote.audio>=3.1.0", False),  # Speaker diarization
        ("funasr", "funasr>=1.1.0", False),
        ("python-docx", "python-docx>=1.1.0", False),
        ("aiofiles", "aiofiles>=23.0.0", False),
    ]

    failed = []
    for name, spec, critical in packages:
        if not install_package(python_exe, name, spec, critical) and critical:
            failed.append(name)

    if failed:
        print(f"\n[VibeVoice] CRITICAL packages failed: {', '.join(failed)}")
    else:
        print("\n[VibeVoice] All critical dependencies installed")

    # NOTE: NeMo and espnet are NOT installed (Linux-only triton, dependency conflicts)

    # Step 5: Install correct CUDA PyTorch build
    print("\n[VibeVoice] Detecting GPU for correct PyTorch CUDA build...")
    cuda_index = detect_pytorch_cuda_index()
    print(f"[VibeVoice]   Selected: {cuda_index}")
    try:
        subprocess.run([str(python_exe), "-m", "pip", "install", "--upgrade",
                        "--force-reinstall", "torch", "--index-url", cuda_index], check=True)
    except subprocess.CalledProcessError:
        subprocess.run([str(python_exe), "-m", "pip", "install", "torch"], check=True)

    # Step 5a: Verify CUDA, force reinstall if unavailable
    print("[VibeVoice] Verifying CUDA availability...")
    r = subprocess.run([str(python_exe), "-c",
                        "import torch; print('CUDA:', torch.cuda.is_available())"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(f"[VibeVoice]   {r.stdout.strip()}")

    if r.returncode == 0 and "CUDA: True" not in r.stdout:
        gpu_name = None
        try:
            gr = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5)
            if gr.returncode == 0 and gr.stdout.strip():
                gpu_name = gr.stdout.strip().split("\n")[0].strip()
        except Exception:
            pass
        if gpu_name:
            print(f"[VibeVoice] GPU detected: {gpu_name} — force-reinstalling PyTorch...")
            subprocess.run([str(python_exe), "-m", "pip", "install", "--upgrade",
                            "--force-reinstall", "--no-cache-dir", "torch",
                            "--index-url", cuda_index], capture_output=True)
            r2 = subprocess.run([str(python_exe), "-c",
                                 "import torch; print('CUDA:', torch.cuda.is_available())"],
                                capture_output=True, text=True)
            if r2.returncode == 0:
                print(f"[VibeVoice]   {r2.stdout.strip()}")

    # Step 5b: Upgrade bitsandbytes
    subprocess.run([str(python_exe), "-m", "pip", "install", "--upgrade",
                    "bitsandbytes", "--only-binary", ":all:"], capture_output=True)

    # Step 6: Verify
    print("\n[VibeVoice] Verifying installation...")
    verify_imports(python_exe)

    # Step 7: Download default model (Whisper)
    model_repo = "openai/whisper-large-v3-turbo"
    print(f"\n[VibeVoice] Downloading default ASR model: {model_repo}")
    try:
        subprocess.run([str(python_exe), "-c",
                        f"from huggingface_hub import snapshot_download; "
                        f"snapshot_download('{model_repo}')"], check=True)
        print("[VibeVoice]   Model downloaded")
    except subprocess.CalledProcessError:
        print("[VibeVoice]   Model download failed — download later from the app.")

    print("\n[VibeVoice] Setup complete!")
    return 0


def install_package(python_exe, name, spec, critical):
    """Install a package with fallback strategies. Uses --no-deps for
    packages with known dependency conflicts (funasr, torchaudio)."""
    no_deps_packages = {"funasr", "torchaudio"}
    use_no_deps = name in no_deps_packages

    # Check if already installed
    r = subprocess.run([str(python_exe), "-c", f"import {name.replace('-', '_')}"],
                       capture_output=True)
    if r.returncode == 0:
        print(f"[VibeVoice]   ✓ {name} (already installed)")
        return True

    print(f"[VibeVoice] Installing {name}...")

    strategies = [
        [spec, "--only-binary", ":all:"],
        [spec],
    ]
    if spec != name:
        strategies.append([name, "--only-binary", ":all:"])
        strategies.append([name])

    for args in strategies:
        cmd = [str(python_exe), "-m", "pip", "install"] + args
        if use_no_deps:
            cmd.append("--no-deps")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            tag = " (no-deps)" if use_no_deps else ""
            print(f"[VibeVoice]   ✓ {name} installed{tag}")
            return True

    level = "CRITICAL" if critical else "optional"
    print(f"[VibeVoice]   {level} {name} FAILED")
    return False


def verify_imports(python_exe):
    critical = [("torch", "PyTorch"), ("transformers", "Transformers"),
                ("librosa", "librosa"), ("sentencepiece", "SentencePiece"),
                ("tokenizers", "Tokenizers"), ("safetensors", "Safetensors"),
                ("accelerate", "Accelerate")]
    for module, name in critical:
        r = subprocess.run([str(python_exe), "-c", f"import {module}; print('OK')"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[VibeVoice]   ✓ {name}: {r.stdout.strip()}")
        else:
            print(f"[VibeVoice]   ❌ {name}: FAILED")

    # Optional packages — missing is a WARNING, not an error. faster-whisper
    # is the primary ASR engine; crisperwhisper is an opt-in alternative.
    optional = [("faster_whisper", "faster-whisper (primary ASR)"),
                ("crisperwhisper", "crisperwhisper (alt ASR, optional)")]
    for module, name in optional:
        r = subprocess.run([str(python_exe), "-c", f"import {module}; print('OK')"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[VibeVoice]   ✓ {name}: {r.stdout.strip()}")
        else:
            print(f"[VibeVoice]   ⚠ {name}: not installed (optional)")

    r = subprocess.run([str(python_exe), "-c",
                        "import torch; print('CUDA:', torch.cuda.is_available()); "
                        "print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        for line in r.stdout.strip().split("\n"):
            print(f"[VibeVoice]   {line}")


if __name__ == "__main__":
    sys.exit(main())
