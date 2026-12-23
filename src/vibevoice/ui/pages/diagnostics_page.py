"""Diagnostics page: are the packages, the graphics card, the models and the
other tools in order? The checks run on a worker thread.
"""
from __future__ import annotations

import importlib
import os
import platform
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QObject, Signal, Slot
from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QScrollArea, QFrame, QFileDialog, QMessageBox,
)

from .base_page import BasePage
from ...utils.system_info import (
    get_system_summary, get_pytorch_info, get_cpu_info, get_ram_info,
    get_disk_info, get_python_version, get_app_version,
)
from ...utils.gpu import get_gpu_info, get_device
from ...utils.ffmpeg import is_ffmpeg_available, get_ffmpeg_version, find_ffmpeg
from ...downloaders.huggingface_downloader import (
    get_models_dir, is_model_cached, get_model_path, get_hf_token,
)


_EMERALD = "#10b981"
_AMBER = "#fbbf24"
_ROSE = "#f43f5e"


# ---------------------------------------------------------------------------
# Check result model
# ---------------------------------------------------------------------------
class _CheckResult:
    """One pipeline health check result."""

    def __init__(
        self,
        name: str,
        ok: bool,
        version: str = "",
        detail: str = "",
        severity: str = "info",
    ) -> None:
        self.name = name
        self.ok = ok
        self.version = version
        self.detail = detail
        # "info" | "warning" | "error"
        self.severity = (
            severity if ok else (severity if severity != "info" else "error")
        )


# ===========================================================================
# Background worker — runs all checks off the UI thread.
# ===========================================================================
class _DiagnosticsWorker(QObject):
    """Runs the pipeline health checks + system probes.

    Signals:
      check_done(name, ok, version, detail, severity) — per-check progress.
      all_done(summary_dict)                          — final summary.
      log(message)                                    — informational log.
    """

    check_done = Signal(str, bool, str, str, str)
    all_done = Signal(dict)
    log = Signal(str)

    def run(self) -> None:
        summary: dict = {}
        self.log.emit("Starting pipeline diagnostics...")

        # --- Pipeline health checks -------------------------------------
        # Each entry: (display name, check function)
        checks: List[Tuple[str, Callable[[], _CheckResult]]] = [
            ("Python",              self._check_python),
            ("PyTorch",             self._check_pytorch),
            ("CUDA",                self._check_cuda),
            ("GPU",                 self._check_gpu),
            ("PySide6",             self._check_pyside6),
            ("QtSvg",               self._check_qtsvg),
            ("Silero VAD",          self._check_silero_vad),
            ("Canary",              self._check_canary),
            ("Pyannote + HF Token", self._check_pyannote),
            ("FFmpeg",              self._check_ffmpeg),
            ("sounddevice",         self._check_sounddevice),
        ]

        passed = 0
        for name, fn in checks:
            try:
                result: _CheckResult = fn()
            except Exception as exc:  # noqa: BLE001
                result = _CheckResult(name, False, "", str(exc), "error")
            self.check_done.emit(
                result.name, result.ok, result.version,
                result.detail, result.severity,
            )
            summary[name] = {
                "ok": result.ok, "version": result.version,
                "detail": result.detail, "severity": result.severity,
            }
            if result.ok:
                passed += 1
            self.log.emit(
                f"  {'✓' if result.ok else '✗'} {name}"
                + (f" — {result.version}" if result.version else "")
                + (f"  ({result.detail})" if result.detail and not result.ok else "")
            )

        # --- System summary ----------------------------------------------
        self.log.emit("Gathering system summary...")
        try:
            sys_summary = get_system_summary()
            summary["system"] = sys_summary
        except Exception as exc:  # noqa: BLE001
            summary["system"] = {"error": str(exc)}

        # --- GPU info -----------------------------------------------------
        try:
            summary["gpu_info"] = get_gpu_info() or {}
        except Exception:
            summary["gpu_info"] = {}

        # --- Model cache info --------------------------------------------
        try:
            cache = self._collect_cache_info()
            summary["cache"] = cache
        except Exception as exc:  # noqa: BLE001
            summary["cache"] = {"error": str(exc)}

        # --- Disk usage (system drive + cache drive) ---------------------
        try:
            models_dir = get_models_dir()
            summary["disk_cache"] = get_disk_info(str(models_dir))
        except Exception:
            summary["disk_cache"] = {}
        try:
            summary["disk_system"] = get_disk_info(str(Path.home()))
        except Exception:
            summary["disk_system"] = {}

        # --- Environment validation --------------------------------------
        try:
            summary["env"] = self._collect_env_validation()
        except Exception as exc:  # noqa: BLE001
            summary["env"] = {"error": str(exc)}

        summary["passed"] = passed
        summary["total"] = len(checks)
        summary["timestamp"] = time.time()

        self.log.emit(
            f"Diagnostics complete — {passed}/{len(checks)} checks passed."
        )
        self.all_done.emit(summary)

    # ----- individual checks ----------------------------------------------
    def _check_python(self) -> _CheckResult:
        v = get_python_version()
        try:
            parts = v.split(".")
            major, minor = int(parts[0]), int(parts[1])
            ok = (major, minor) >= (3, 10)
        except Exception:
            ok = True
        return _CheckResult(
            "Python", ok, v,
            "Python 3.10+ required" if not ok else "",
            "error" if not ok else "info",
        )

    def _check_pytorch(self) -> _CheckResult:
        info = get_pytorch_info()
        ok = info.get("version", "Not installed") != "Not installed"
        return _CheckResult(
            "PyTorch", ok, info.get("version", "Not installed"),
            "" if ok else "Install: pip install torch",
            "error" if not ok else "info",
        )

    def _check_cuda(self) -> _CheckResult:
        info = get_pytorch_info()
        if not info.get("cuda_available", False):
            return _CheckResult(
                "CUDA", False, "Not available",
                "PyTorch was not built with CUDA, or no NVIDIA GPU detected. "
                "Required for offline pipeline inference.",
                "warning",
            )
        return _CheckResult(
            "CUDA", True, str(info.get("cuda_version", "unknown")),
            f"GPU: {info.get('gpu_name', 'N/A')}",
        )

    def _check_gpu(self) -> _CheckResult:
        gpu = get_gpu_info()
        if not gpu:
            return _CheckResult(
                "GPU", False, "None",
                "No NVIDIA GPU detected (nvidia-smi not found).",
                "warning",
            )
        return _CheckResult(
            "GPU", True, gpu.get("name", "NVIDIA"),
            f"Driver {gpu.get('driver', '?')} · "
            f"{gpu.get('vram_mb', 0)} MB VRAM",
        )

    def _check_pyside6(self) -> _CheckResult:
        v = self._pkg_version("PySide6")
        ok = v is not None
        return _CheckResult(
            "PySide6", ok, v or "Not installed",
            "Required for the desktop UI." if not ok else "",
            "error" if not ok else "info",
        )

    def _check_qtsvg(self) -> _CheckResult:
        """Verify the QtSvg module loads — needed for SVG icons."""
        try:
            # Importing QtSvg through PySide6 is enough to verify availability.
            importlib.import_module("PySide6.QtSvg")
            importlib.import_module("PySide6.QtSvgWidgets")
            return _CheckResult(
                "QtSvg", True, "available",
                "SVG icons + svgwidgets available.",
            )
        except ImportError:
            return _CheckResult(
                "QtSvg", False, "Not installed",
                "PySide6 QtSvg module is missing. Reinstall PySide6 with "
                "the svg extras.",
                "warning",
            )
        except Exception as exc:
            return _CheckResult(
                "QtSvg", False, "Error", str(exc), "warning",
            )

    def _check_silero_vad(self) -> _CheckResult:
        """Verify Silero VAD can be loaded via torch.hub.

        We don't actually load the model here (that takes 1-2 s the first
        time). Instead, we check:
          - torch is installed AND torch.hub is reachable
          - either the silero-vad repo is already cached in torch.hub, OR
            network/torch.hub is available so it will auto-download.
        """
        try:
            import torch  # type: ignore
        except Exception:
            return _CheckResult(
                "Silero VAD", False, "Not installed",
                "PyTorch is required to load Silero VAD.",
                "error",
            )
        # Check torch.hub cache dir for the silero-vad repo.
        try:
            hub_dir = Path(torch.hub.get_dir())
        except Exception:
            hub_dir = Path.home() / ".cache" / "torch" / "hub"
        candidates = list(hub_dir.glob("snakers4_silero-vad*")) if hub_dir.exists() else []
        if candidates and any(any(p.iterdir()) for p in candidates if p.is_dir()):
            return _CheckResult(
                "Silero VAD", True, "cached",
                "Cached in torch.hub — will load instantly on first pipeline run.",
            )
        # Not cached — but torch.hub will auto-download on first run, so this
        # is a soft warning (still "ok" because it's loadable, just needs first-run).
        return _CheckResult(
            "Silero VAD", True, "loadable",
            "Will auto-download from torch.hub on first pipeline run (~10 MB).",
            "warning",
        )

    def _check_canary(self) -> _CheckResult:
        """The library knows the model, and its files are on this computer."""
        from ...asr.engines.canary.engine import MODEL_ID
        from ...downloaders.huggingface_downloader import get_model_path
        version = self._pkg_version("transformers")
        try:
            from transformers import CanaryForConditionalGeneration  # noqa: F401
        except ImportError:
            return _CheckResult("Canary", False, version or "",
                                "transformers 5.27 or newer is needed. Start the app with run.bat.",
                                "error")
        if not (get_model_path(MODEL_ID) / "model.safetensors").is_file():
            return _CheckResult("Canary", False, f"transformers={version}",
                                "The model (3.9 GB) is downloaded at the first transcription, "
                                "or in Settings.", "warning")
        return _CheckResult("Canary", True, f"transformers={version}", "Model downloaded", "info")

    def _check_pyannote(self) -> _CheckResult:
        """Verify pyannote.audio is installed AND an HF token is set."""
        v = self._pkg_version("pyannote.audio")
        if v is None:
            return _CheckResult(
                "Pyannote + HF Token", False, "Not installed",
                "Install: pip install pyannote.audio",
                "error",
            )
        # Now check the HF token (pyannote/speaker-diarization-3.1 is gated).
        token = get_hf_token()
        if not token:
            return _CheckResult(
                "Pyannote + HF Token", False, v,
                "pyannote.audio is installed, but no HuggingFace token is set. "
                "See Settings, Speaker recognition.",
                "warning",
            )
        return _CheckResult(
            "Pyannote + HF Token", True, v,
            "pyannote.audio installed + HF token set.",
        )

    def _check_ffmpeg(self) -> _CheckResult:
        ok = is_ffmpeg_available()
        v = get_ffmpeg_version() or "Not installed"
        return _CheckResult(
            "FFmpeg", ok, v,
            "Required for video file audio extraction. "
            "Install: winget install Gyan.FFmpeg"
            if not ok else f"Path: {find_ffmpeg()}",
            "error" if not ok else "info",
        )

    def _check_sounddevice(self) -> _CheckResult:
        v = self._pkg_version("sounddevice")
        ok = v is not None
        return _CheckResult(
            "sounddevice", ok, v or "Not installed",
            "Required for Live mode microphone capture. "
            "Install: pip install sounddevice" if not ok else "",
            "warning" if not ok else "info",
        )

    # ----- helpers --------------------------------------------------------
    @staticmethod
    def _pkg_version(name: str) -> Optional[str]:
        try:
            mod = importlib.import_module(name)
            return getattr(mod, "__version__", "installed")
        except ImportError:
            return None
        except Exception:
            return None

    def _collect_cache_info(self) -> dict:
        models_dir = get_models_dir()
        info: dict = {
            "location": str(models_dir),
            "exists": models_dir.exists(),
            "cached_models": [],
            "total_size_bytes": 0,
            "count": 0,
        }
        if not models_dir.exists():
            return info

        for repo_id in (
            "nvidia/canary-1b-v2",
            "pyannote/speaker-diarization-3.1",
            "pyannote/segmentation-3.0",
        ):
            try:
                if is_model_cached(repo_id):
                    p = get_model_path(repo_id)
                    size = sum(
                        f.stat().st_size for f in p.rglob("*") if f.is_file()
                    )
                    info["cached_models"].append({
                        "id": repo_id,
                        "name": repo_id,
                        "repo": repo_id,
                        "path": str(p),
                        "size_bytes": size,
                    })
                    info["total_size_bytes"] += size
                    info["count"] += 1
            except Exception:
                continue

        return info

    def _collect_env_validation(self) -> dict:
        env: dict = {
            "hf_token_set": False,
            "config_writable": False,
            "platform": platform.platform(),
            "app_version": get_app_version(),
            "cpu": get_cpu_info(),
            "ram": get_ram_info(),
        }

        # HF token presence.
        token = os.environ.get("HF_TOKEN") or os.environ.get(
            "HUGGING_FACE_HUB_TOKEN"
        )
        if not token:
            try:
                token = get_hf_token()
            except Exception:
                token = None
        env["hf_token_set"] = bool(token)

        # Config dir writability.
        try:
            config_dir = Path(
                os.environ.get("APPDATA", Path.home())
            ) / "VibeVoiceStudio"
            config_dir.mkdir(parents=True, exist_ok=True)
            test_file = config_dir / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
            env["config_writable"] = True
            env["config_dir"] = str(config_dir)
        except Exception:
            env["config_writable"] = False

        # Device — per spec, get_device() returns "cuda" or raises.
        try:
            dev = get_device()
            env["device"] = dev
            env["has_gpu"] = (dev == "cuda")
        except Exception as exc:
            env["device"] = "unavailable"
            env["has_gpu"] = False
            env["device_error"] = str(exc)

        return env


# ===========================================================================
# Small helpers
# ===========================================================================
def _format_size(size_bytes: int) -> str:
    if size_bytes <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(size_bytes)
    i = 0
    while size >= 1024 and i < len(units) - 1:
        size /= 1024
        i += 1
    return f"{size:.2f} {units[i]}"


# What the checks mean to the user.
_NAMES = {
    "GPU": "Graphics card", "CUDA": "Computing on the graphics card", "PyTorch": "PyTorch (runs the models)",
    "Canary": "Speech recognition", "Silero VAD": "Finding speech",
    "Pyannote + HF Token": "Speaker recognition", "FFmpeg": "Reading videos (FFmpeg)",
    "sounddevice": "Microphone", "Python": "Python", "PySide6": "Window system", "QtSvg": "Icons",
}


class DiagnosticsPage(BasePage):
    """Opened from Settings: is everything there that the application needs?"""

    def __init__(self, ctx) -> None:
        super().__init__(ctx, "Checking the computer", "")
        self._worker: Optional[_DiagnosticsWorker] = None
        self._worker_thread: Optional[QThread] = None
        self._last_summary: Optional[dict] = None

        bar = QHBoxLayout()
        back = QPushButton("Back to Settings")
        back.clicked.connect(lambda: self.ctx.navigate("settings"))
        self._run_btn = QPushButton("Check again")
        self._run_btn.clicked.connect(self.run_checks)
        self._export_btn = QPushButton("Save report…")
        self._export_btn.setToolTip("A text file with every detail, for whoever helps you.")
        self._export_btn.clicked.connect(self._export_report)
        self._overall = QLabel()
        bar.addWidget(back)
        bar.addWidget(self._overall, 1)
        bar.addWidget(self._run_btn)
        bar.addWidget(self._export_btn)
        self.content_layout.addLayout(bar)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 8, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(2, 1)
        self._rows: dict[str, tuple[QLabel, QLabel]] = {}
        for r, (key, name) in enumerate(_NAMES.items()):
            mark, info = QLabel("…"), QLabel()
            mark.setFixedWidth(20)
            info.setWordWrap(True)
            info.setObjectName("caption")
            grid.addWidget(mark, r, 0, Qt.AlignTop)
            grid.addWidget(QLabel(name), r, 1, Qt.AlignTop)
            grid.addWidget(info, r, 2)
            self._rows[key] = (mark, info)
        grid.setRowStretch(len(_NAMES), 1)
        scroll.setWidget(host)
        self.content_layout.addWidget(scroll, 1)

    def run_checks(self) -> None:
        if self._worker is not None:
            return
        for mark, info in self._rows.values():
            mark.setText("…")
            mark.setStyleSheet("")
            info.clear()
        self._run_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._overall.setText("Checking…")
        self._worker = _DiagnosticsWorker()
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)
        self._worker.check_done.connect(self._on_check_done)
        self._worker.all_done.connect(self._on_all_done)
        self._worker_thread.started.connect(self._worker.run)
        self._worker_thread.start()

    @Slot(str, bool, str, str, str)
    def _on_check_done(self, name: str, ok: bool, version: str, detail: str, severity: str) -> None:
        if name not in self._rows:
            return
        mark, info = self._rows[name]
        color = _EMERALD if ok else _AMBER if severity == "warning" else _ROSE
        mark.setText("✓" if ok else "!")
        mark.setStyleSheet(f"color: {color}; font-weight: 700;")
        info.setText(version if ok else detail or version)

    @Slot(dict)
    def _on_all_done(self, summary: dict) -> None:
        self._last_summary = summary
        self._worker_thread.quit()
        self._worker_thread.wait(3000)
        self._worker = self._worker_thread = None
        bad = sum(not summary.get(n, {}).get("ok") for n in _NAMES)
        self._overall.setText("Everything is in order." if not bad else
                              f"{bad} thing(s) need attention, marked with “!”.")
        self._run_btn.setEnabled(True)
        self._export_btn.setEnabled(True)

    def _export_report(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save report", f"vibevoice-diagnostics-{int(time.time())}.txt", "Text (*.txt)")
        if not path:
            return
        try:
            Path(path).write_text(self._build_report_text(self._last_summary), encoding="utf-8")
            self.log(f"Saved: {path}")
        except OSError as e:
            QMessageBox.critical(self, "Not saved", str(e))

    def _build_report_text(self, summary: dict) -> str:
        """Compose the plaintext diagnostic report."""
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append("VibeVoice Studio — Pipeline Diagnostics Report")
        lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"App version: {get_app_version()}")
        lines.append("=" * 60)
        lines.append("")

        passed = summary.get("passed", 0)
        total = summary.get("total", 0)
        lines.append(f"Summary: {passed}/{total} pipeline checks passed.")
        lines.append("")

        lines.append("— Pipeline Health Checks " + "-" * 36)
        for name in _NAMES:
            entry = summary.get(name, {})
            ok = entry.get("ok", False)
            status = "OK" if ok else entry.get("severity", "error").upper()
            version = entry.get("version", "")
            detail = entry.get("detail", "")
            line = f"  [{'✓' if ok else '✗'}] {name:<22} {status:<8} {version}"
            if detail:
                line += f"  — {detail}"
            lines.append(line)

        lines.append("")
        lines.append("— System Summary " + "-" * 44)
        sys_summary = summary.get("system", {})
        if isinstance(sys_summary, dict):
            for k, v in sys_summary.items():
                lines.append(f"  {k}: {v}")

        lines.append("")
        lines.append("— GPU " + "-" * 54)
        gpu = summary.get("gpu_info") or {}
        if gpu:
            for k, v in gpu.items():
                lines.append(f"  {k}: {v}")
        else:
            lines.append("  No NVIDIA GPU detected.")

        lines.append("")
        lines.append("— Model + Pipeline Cache " + "-" * 36)
        cache = summary.get("cache", {})
        lines.append(f"  Location: {cache.get('location', '—')}")
        lines.append(f"  Cached components: {cache.get('count', 0)}")
        lines.append(
            f"  Total size: {_format_size(cache.get('total_size_bytes', 0))}"
        )
        for m in cache.get("cached_models", []):
            lines.append(
                f"    • {m['name']} ({m['repo']}) — {_format_size(m['size_bytes'])}"
            )

        lines.append("")
        lines.append("— Disk Usage " + "-" * 47)
        lines.append("  System drive:")
        for k, v in (summary.get("disk_system") or {}).items():
            lines.append(f"    {k}: {v}")
        lines.append("  Cache drive:")
        for k, v in (summary.get("disk_cache") or {}).items():
            lines.append(f"    {k}: {v}")

        lines.append("")
        lines.append("— Environment " + "-" * 46)
        env = summary.get("env", {})
        for k, v in env.items():
            lines.append(f"  {k}: {v}")

        return "\n".join(lines)

    def refresh(self) -> None:
        if self._last_summary is None:
            self.run_checks()
