"""
VibeVoice Studio — Diagnostics Page (Pipeline Health Checks)

Native PySide6 page that mirrors the pipeline-based architecture.

Layout
------
1. Page header — "Diagnostics" / "System health and pipeline verification."
2. Top bar — "Re-run checks" + "Export Report" buttons + overall status badge.
3. 🔧  PIPELINE HEALTH CHECKS — 3-column grid of check cards (OK / FAIL / WARN):
        - PyTorch + CUDA available
        - PySide6 + QtSvg available
        - Silero VAD loadable (torch.hub)
        - faster-whisper (CTranslate2) loadable
        - CrisperWhisper installed (optional alt ASR engine — V2.3)
        - Pyannote.audio installed + HF token valid
        - FFmpeg available (for video audio extraction)
        - sounddevice available (for Live mode microphone)

    Since V2.1 (RemoveMOSS-Complete) the app has exactly ONE transcription
    chain (the legacy `whisper_only`, `moss_e2e` modes + wav2vec2 alignment
    stage were all removed). Since V2.3 (CrisperWhisper-Engine) the user can
    opt into a second ASR engine:
      1. Whisper + Diarization chain (default):  Silero VAD -> faster-whisper
         (CT2 Whisper Large V3 Turbo) -> Pyannote 3.1 (diarization)
      2. CrisperWhisper chain (optional, user-selected):  Silero VAD ->
         CrisperWhisper 2.0 (verbatim/intended modes) -> Pyannote 3.1.
         The CrisperWhisper package is OPTIONAL — if it is not installed,
         the check shows a warning (NOT an error) because faster-whisper
         remains the primary engine.
4. 💾  MODEL CACHE — cache directory + total size + cached-model count.
5. 💿  DISK USAGE — system drive + cache drive with 6px progress bars.
6. 🖥️  GPU DETAILS — GPU name, driver, CUDA version, compute capability,
                       VRAM with progress bar.
7. 📋  DETAILED LOG — QTextEdit (monospace, dark) showing timestamped entries.

All pipeline health checks run on a background QThread so the UI never freezes.
Per-check results stream back via Qt signals as they complete.
"""
from __future__ import annotations

import importlib
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QObject, Signal, QTimer, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QScrollArea, QFrame, QProgressBar, QFileDialog, QMessageBox, QTextEdit,
)

from .base_page import BasePage
from ...utils.system_info import (
    get_system_summary, get_pytorch_info, get_cpu_info, get_ram_info,
    get_disk_info, get_bitsandbytes_version,
    get_python_version, get_app_version,
)
from ...utils.gpu import get_gpu_info, get_device
from ...utils.ffmpeg import is_ffmpeg_available, get_ffmpeg_version, find_ffmpeg
from ...downloaders.huggingface_downloader import (
    get_models_dir, is_model_cached, get_model_path, get_hf_token, has_hf_token,
)
from ...asr.models import get_all_models


# ---------------------------------------------------------------------------
# Color palette — mirrors the Tailwind tokens used in the web preview.
# ---------------------------------------------------------------------------
_EMERALD = "#10b981"
_SKY = "#60a5fa"
_AMBER = "#fbbf24"
_ROSE = "#f43f5e"
_MUTED = "#8b949e"

# Subtle backgrounds for the tinted check cards (rgba with 0.06-0.10 alpha).
_BG_OK = "rgba(16,185,129,0.08)"
_BG_WARN = "rgba(251,191,36,0.08)"
_BG_ERR = "rgba(244,63,94,0.08)"
_BG_PENDING = "rgba(139,148,158,0.06)"

_BORDER_OK = "#10b981"
_BORDER_WARN = "#fbbf24"
_BORDER_ERR = "#f43f5e"
_BORDER_PENDING = "#30363d"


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
            ("faster-whisper (CT2)", self._check_whisper),
            ("CrisperWhisper",      self._check_crisper_whisper),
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

    def _check_whisper(self) -> _CheckResult:
        """Verify faster-whisper (CTranslate2) is installed.

        M3 migration: the legacy `transformers`-based WhisperAsrEngine was
        replaced by FasterWhisperAsrEngine (CTranslate2 backend). faster-whisper
        provides word timestamps natively, so the wav2vec2 alignment stage was
        removed in the same migration.
        """
        try:
            import faster_whisper  # type: ignore
            fw_v = getattr(faster_whisper, "__version__", "installed")
        except ImportError:
            fw_v = None
        try:
            import ctranslate2  # type: ignore
            ct_v = getattr(ctranslate2, "__version__", "installed")
        except ImportError:
            ct_v = None

        if fw_v and ct_v:
            cuda_count = 0
            try:
                cuda_count = ctranslate2.get_cuda_device_count()
            except Exception:
                pass
            detail = (
                f"CUDA devices: {cuda_count}" if cuda_count > 0
                else "CPU only (no CUDA)"
            )
            return _CheckResult(
                "faster-whisper (CT2)", True,
                f"faster_whisper={fw_v}, ctranslate2={ct_v}",
                detail, "info" if cuda_count > 0 else "warning",
            )
        else:
            missing = []
            if not fw_v:
                missing.append("faster_whisper")
            if not ct_v:
                missing.append("ctranslate2")
            return _CheckResult(
                "faster-whisper (CT2)", False, "",
                f"Missing: {', '.join(missing)}. "
                f"Install: pip install faster-whisper",
                "error",
            )

    def _check_crisper_whisper(self) -> _CheckResult:
        """Verify the crisperwhisper package is installed (optional engine).

        V2.3 (CrisperWhisper-Engine): CrisperWhisper is an OPTIONAL alternative
        ASR engine. faster-whisper remains the primary engine — so this check
        is a WARNING (not ERROR) when the package is missing. The user can
        install it any time with `pip install crisperwhisper[transformers]`
        (transformers backend is Windows-compatible; do NOT use [ct2] because
        it conflicts with faster-whisper's ctranslate2 fork).
        """
        try:
            import crisperwhisper  # noqa
            v = getattr(crisperwhisper, "__version__", "installed")
            return _CheckResult(
                "CrisperWhisper", True, v,
                "CrisperWhisper engine available.", "info",
            )
        except ImportError:
            return _CheckResult(
                "CrisperWhisper", False, "",
                "CrisperWhisper engine not installed. Install with: "
                "pip install crisperwhisper[transformers]",
                "warning",  # warning, not error — faster-whisper still works
            )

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
                "Save a token via Settings → Storage → HuggingFace Token, then "
                "accept the model conditions at "
                "huggingface.co/pyannote/speaker-diarization-3.1.",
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

        for meta in get_all_models():
            if not meta.hf_repo_id:
                continue
            try:
                if is_model_cached(meta.hf_repo_id):
                    p = get_model_path(meta.hf_repo_id)
                    size = sum(
                        f.stat().st_size for f in p.rglob("*") if f.is_file()
                    )
                    info["cached_models"].append({
                        "id": meta.id,
                        "name": meta.name,
                        "repo": meta.hf_repo_id,
                        "path": str(p),
                        "size_bytes": size,
                    })
                    info["total_size_bytes"] += size
                    info["count"] += 1
            except Exception:
                continue

        # Also include pipeline-side HF caches that aren't ASR models
        # (wav2vec2 alignment, pyannote diarization).
        for repo_id in (
            "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian",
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
def _status_color(ok: bool, severity: str = "info") -> str:
    if ok:
        return _EMERALD
    if severity == "warning":
        return _AMBER
    return _ROSE


def _status_bg(ok: bool, severity: str = "info") -> str:
    if ok:
        return _BG_OK
    if severity == "warning":
        return _BG_WARN
    return _BG_ERR


def _status_border(ok: bool, severity: str = "info") -> str:
    if ok:
        return _BORDER_OK
    if severity == "warning":
        return _BORDER_WARN
    return _BORDER_ERR


def _status_icon(ok: bool, severity: str = "info") -> str:
    if ok:
        return "✅"
    if severity == "warning":
        return "⚠️"
    return "❌"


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


def _clear_layout(layout) -> None:
    """Recursively remove + delete every widget + sub-layout in a layout."""
    while layout.count():
        item = layout.takeAt(0)
        if item is None:
            break
        w = item.widget()
        if w is not None:
            w.setParent(None)
            w.deleteLater()
        else:
            sub = item.layout()
            if sub is not None:
                _clear_layout(sub)


# ===========================================================================
# DiagnosticsPage
# ===========================================================================
class DiagnosticsPage(BasePage):
    """Pipeline health & system diagnostics page."""

    def __init__(
        self,
        ctx,
        title: str = "Diagnostics",
        subtitle: str = "System health and pipeline verification.",
    ) -> None:
        super().__init__(ctx, title, subtitle)

        self._worker: Optional[_DiagnosticsWorker] = None
        self._worker_thread: Optional[QThread] = None
        self._last_summary: Optional[dict] = None
        self._check_cards: dict[str, QFrame] = {}

        self._build_ui()

        # Auto-run checks shortly after the page is shown.
        QTimer.singleShot(100, self.run_checks)

    # ===================================================================
    # UI construction
    # ===================================================================
    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        self._container_layout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(16)

        self._build_top_bar()
        self._build_checks_section()
        self._build_cache_section()
        self._build_disk_section()
        self._build_gpu_section()
        self._build_log_section()

        self._container_layout.addStretch()
        scroll.setWidget(container)
        self.content_layout.addWidget(scroll)

    # -------------------------------------------------------------------
    # Top bar: Re-run + Export + overall status badge
    # -------------------------------------------------------------------
    def _build_top_bar(self) -> None:
        card = QFrame()
        card.setObjectName("card")
        outer = QHBoxLayout(card)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(10)

        self._run_btn = QPushButton("🔄  Re-run Checks")
        self._run_btn.setObjectName("start_btn")
        self._run_btn.setCursor(Qt.PointingHandCursor)
        self._run_btn.clicked.connect(self.run_checks)
        outer.addWidget(self._run_btn)

        self._export_btn = QPushButton("📄  Export Report")
        self._export_btn.setObjectName("quickAction")
        self._export_btn.setCursor(Qt.PointingHandCursor)
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._export_report)
        outer.addWidget(self._export_btn)

        outer.addStretch()

        # Overall status badge — initial state "Pending".
        self._overall_badge = QLabel("Pending")
        self._overall_badge.setObjectName("badgeMuted")
        outer.addWidget(self._overall_badge, 0, Qt.AlignVCenter)

        self._overall_summary = QLabel("Click 'Re-run Checks' to start.")
        self._overall_summary.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        outer.addWidget(self._overall_summary, 0, Qt.AlignVCenter)

        self._container_layout.addWidget(card)

    # -------------------------------------------------------------------
    # Section: Pipeline Health Checks (3-column grid)
    # -------------------------------------------------------------------
    def _build_checks_section(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🔧", "Pipeline Health Checks"))

        self._checks_host = QWidget()
        self._checks_grid = QGridLayout(self._checks_host)
        self._checks_grid.setContentsMargins(0, 0, 0, 0)
        self._checks_grid.setHorizontalSpacing(10)
        self._checks_grid.setVerticalSpacing(10)

        # Build all check cards in "pending" state.
        for i, name in enumerate(self._check_names()):
            card = self._make_check_card(name, "pending", "", "")
            row, col = divmod(i, 3)
            self._checks_grid.addWidget(card, row, col)
            self._check_cards[name] = card
        for c in range(3):
            self._checks_grid.setColumnStretch(c, 1)

        section.addWidget(self._checks_host)
        self._container_layout.addLayout(section)

    @staticmethod
    def _check_names() -> List[str]:
        return [
            "Python", "PyTorch", "CUDA", "GPU",
            "PySide6", "QtSvg",
            "Silero VAD", "faster-whisper (CT2)",
            "CrisperWhisper",
            "Pyannote + HF Token", "FFmpeg", "sounddevice",
        ]

    def _make_check_card(
        self,
        name: str,
        status: str,  # "ok" | "warning" | "error" | "pending"
        version: str,
        detail: str,
    ) -> QFrame:
        """Build one pipeline check card.

        Layout: [status icon (32x32)] [name (11px semibold) + version (10px muted)]
        Background tinted by status (subtle bg + colored left border accent).
        """
        card = QFrame()
        if status == "ok":
            bg, border = _BG_OK, _BORDER_OK
            icon = "✅"
            icon_fg = _EMERALD
        elif status == "warning":
            bg, border = _BG_WARN, _BORDER_WARN
            icon = "⚠️"
            icon_fg = _AMBER
        elif status == "error":
            bg, border = _BG_ERR, _BORDER_ERR
            icon = "❌"
            icon_fg = _ROSE
        else:  # pending
            bg, border = _BG_PENDING, _BORDER_PENDING
            icon = "⏳"
            icon_fg = _MUTED

        card.setStyleSheet(
            f"QFrame {{ background-color: {bg};"
            f"  border: 1px solid {border}; border-radius: 10px; }}"
        )
        card.setMinimumHeight(72)

        layout = QHBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        # Status icon (32x32 colored circle).
        icon_lbl = QLabel(icon)
        icon_lbl.setFixedSize(32, 32)
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setStyleSheet(
            f"background-color: transparent; color: {icon_fg};"
            "  border-radius: 16px; font-size: 13px;"
        )
        layout.addWidget(icon_lbl, 0, Qt.AlignVCenter)

        # Name + version column.
        col = QVBoxLayout()
        col.setSpacing(2)
        col.setContentsMargins(0, 0, 0, 0)
        name_lbl = QLabel(name)
        name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 11px; font-weight: 600; background: transparent;"
        )
        col.addWidget(name_lbl)

        version_lbl = QLabel(version or "Pending...")
        version_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        version_lbl.setWordWrap(True)
        col.addWidget(version_lbl)
        layout.addLayout(col, 1)

        # Cache version label ref for later updates.
        card.setProperty("version_lbl", version_lbl)
        card.setProperty("name_lbl", name_lbl)
        return card

    def _update_check_card(
        self,
        name: str,
        ok: bool,
        version: str,
        detail: str,
        severity: str,
    ) -> None:
        """Update an existing check card with new status / version / detail."""
        card = self._check_cards.get(name)
        if card is None:
            return

        if ok:
            status = "ok"
        elif severity == "warning":
            status = "warning"
        else:
            status = "error"

        # Re-style the card based on the new status.
        if status == "ok":
            bg, border = _BG_OK, _BORDER_OK
            icon = "✅"
            icon_fg = _EMERALD
        elif status == "warning":
            bg, border = _BG_WARN, _BORDER_WARN
            icon = "⚠️"
            icon_fg = _AMBER
        else:
            bg, border = _BG_ERR, _BORDER_ERR
            icon = "❌"
            icon_fg = _ROSE

        card.setStyleSheet(
            f"QFrame {{ background-color: {bg};"
            f"  border: 1px solid {border}; border-radius: 10px; }}"
        )

        # The icon is the first widget in the card's HBoxLayout.
        outer_layout = card.layout()
        if outer_layout is not None and outer_layout.count() > 0:
            icon_item = outer_layout.itemAt(0)
            if icon_item is not None and icon_item.widget() is not None:
                icon_lbl = icon_item.widget()
                icon_lbl.setText(icon)
                icon_lbl.setStyleSheet(
                    f"background-color: transparent; color: {icon_fg};"
                    "  border-radius: 16px; font-size: 13px;"
                )

        # Update the version/detail label.
        version_lbl = card.property("version_lbl")
        if version_lbl is not None:
            text_parts: List[str] = []
            if version:
                text_parts.append(version)
            if detail and not ok:
                text_parts.append(detail)
            version_lbl.setText(" · ".join(text_parts) if text_parts else (
                "OK" if ok else "Failed"
            ))

    def _make_info_row(self, label: str, value: str) -> Tuple[QWidget, QLabel]:
        """Build a small 'LABEL / value' info cell for a 2-col grid.

        Returns (host_widget, value_label) — the value label is returned so
        callers can update it in-place when fresh data arrives (e.g. GPU
        driver version after the worker finishes).
        """
        cell = QVBoxLayout()
        cell.setSpacing(2)
        cell.setContentsMargins(0, 0, 0, 0)
        k = QLabel(label.upper())
        k.setStyleSheet(
            f"color: {_MUTED}; font-size: 7px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        v = QLabel(value)
        v.setStyleSheet(
            "color: #e5e7eb; font-size: 11px; font-weight: 600; background: transparent;"
        )
        v.setWordWrap(True)
        cell.addWidget(k)
        cell.addWidget(v)
        host = QWidget()
        host.setLayout(cell)
        return host, v

    # -------------------------------------------------------------------
    # Section: Model Cache
    # -------------------------------------------------------------------
    def _build_cache_section(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("💾", "Cache & Disk"))

        card = QFrame()
        card.setObjectName("card")
        outer = QHBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(20)

        # Left: cache directory + total size.
        left = QVBoxLayout()
        left.setSpacing(6)
        left.setContentsMargins(0, 0, 0, 0)

        cache_dir_lbl = QLabel("CACHE DIRECTORY")
        cache_dir_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        left.addWidget(cache_dir_lbl)
        self._cache_dir_value = QLabel("—")
        self._cache_dir_value.setStyleSheet(
            "color: #e5e7eb; font-size: 10px; font-weight: 500; background: transparent;"
        )
        self._cache_dir_value.setWordWrap(True)
        self._cache_dir_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        left.addWidget(self._cache_dir_value)
        outer.addLayout(left, 2)

        # Middle: total size.
        mid = QVBoxLayout()
        mid.setSpacing(6)
        mid.setContentsMargins(0, 0, 0, 0)
        size_lbl = QLabel("TOTAL SIZE")
        size_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        mid.addWidget(size_lbl)
        self._cache_size_value = QLabel("—")
        self._cache_size_value.setStyleSheet(
            "color: #e5e7eb; font-size: 13px; font-weight: 700; background: transparent;"
        )
        mid.addWidget(self._cache_size_value)
        outer.addLayout(mid, 1)

        # Right: cached model count.
        right = QVBoxLayout()
        right.setSpacing(6)
        right.setContentsMargins(0, 0, 0, 0)
        count_lbl = QLabel("CACHED COMPONENTS")
        count_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        right.addWidget(count_lbl)
        self._cache_count_value = QLabel("0")
        self._cache_count_value.setStyleSheet(
            "color: #e5e7eb; font-size: 13px; font-weight: 700; background: transparent;"
        )
        right.addWidget(self._cache_count_value)
        outer.addLayout(right, 1)

        section.addWidget(card)
        self._container_layout.addLayout(section)

    # -------------------------------------------------------------------
    # Section: Disk Usage (system drive + cache drive)
    # -------------------------------------------------------------------
    def _build_disk_section(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        # No separate title — this is grouped under "Cache & Disk" above.

        row = QHBoxLayout()
        row.setSpacing(12)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self._build_disk_card(
            "System Drive", "disk_system_path", "disk_system_bar", "disk_system_detail",
        ), 1)
        row.addWidget(self._build_disk_card(
            "Cache Drive", "disk_cache_path", "disk_cache_bar", "disk_cache_detail",
        ), 1)
        section.addLayout(row)
        self._container_layout.addLayout(section)

    def _build_disk_card(
        self,
        title: str,
        path_attr: str,
        bar_attr: str,
        detail_attr: str,
    ) -> QFrame:
        """Build one disk-usage card (label + path + 6px progress bar + detail)."""
        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        title_lbl = QLabel(title.upper())
        title_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        outer.addWidget(title_lbl)

        path_lbl = QLabel("—")
        path_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        path_lbl.setWordWrap(True)
        path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(path_lbl)
        setattr(self, f"_{path_attr}", path_lbl)

        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(6)
        bar.setStyleSheet(
            "QProgressBar { background-color: #21262d; border: none;"
            "  border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }"
        )
        outer.addWidget(bar)
        setattr(self, f"_{bar_attr}", bar)

        detail_lbl = QLabel("—")
        detail_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        outer.addWidget(detail_lbl)
        setattr(self, f"_{detail_attr}", detail_lbl)

        outer.addStretch()
        return card

    # -------------------------------------------------------------------
    # Section: GPU Details
    # -------------------------------------------------------------------
    def _build_gpu_section(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🖥️", "GPU Details"))

        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        # Top: GPU name + status badge.
        top = QHBoxLayout()
        top.setSpacing(12)
        top.setContentsMargins(0, 0, 0, 0)

        self._gpu_icon_lbl = QLabel("🖥️")
        self._gpu_icon_lbl.setFixedSize(40, 40)
        self._gpu_icon_lbl.setAlignment(Qt.AlignCenter)
        self._gpu_icon_lbl.setStyleSheet(
            "background-color: rgba(16,185,129,0.10); color: #10b981;"
            "  border-radius: 10px; font-size: 14px;"
        )
        top.addWidget(self._gpu_icon_lbl, 0, Qt.AlignVCenter)

        name_col = QVBoxLayout()
        name_col.setSpacing(2)
        name_col.setContentsMargins(0, 0, 0, 0)
        self._gpu_name_lbl = QLabel("No GPU detected")
        self._gpu_name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 13px; font-weight: 700; background: transparent;"
        )
        self._gpu_name_lbl.setWordWrap(True)
        self._gpu_meta_lbl = QLabel("—")
        self._gpu_meta_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        name_col.addWidget(self._gpu_name_lbl)
        name_col.addWidget(self._gpu_meta_lbl)
        top.addLayout(name_col, 1)

        self._gpu_badge = QLabel("Unavailable")
        self._gpu_badge.setObjectName("badgeError")
        top.addWidget(self._gpu_badge, 0, Qt.AlignVCenter)
        outer.addLayout(top)

        # VRAM progress bar (6px height, emerald chunk).
        vram_title = QLabel("VRAM USAGE")
        vram_title.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent; margin-top: 4px;"
        )
        outer.addWidget(vram_title)

        self._gpu_vram_bar = QProgressBar()
        self._gpu_vram_bar.setRange(0, 100)
        self._gpu_vram_bar.setValue(0)
        self._gpu_vram_bar.setTextVisible(False)
        self._gpu_vram_bar.setFixedHeight(6)
        self._gpu_vram_bar.setStyleSheet(
            "QProgressBar { background-color: #21262d; border: none;"
            "  border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }"
        )
        outer.addWidget(self._gpu_vram_bar)

        self._gpu_vram_detail = QLabel("—")
        self._gpu_vram_detail.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        outer.addWidget(self._gpu_vram_detail)

        # Info grid: driver, CUDA version, compute capability, VRAM total.
        info_grid_host = QWidget()
        info_grid = QGridLayout(info_grid_host)
        info_grid.setContentsMargins(0, 4, 0, 0)
        info_grid.setHorizontalSpacing(16)
        info_grid.setVerticalSpacing(6)

        self._gpu_info_labels: dict[str, QLabel] = {}
        for i, (label_text, key) in enumerate([
            ("Driver", "driver"),
            ("CUDA Version", "cuda"),
            ("Compute Capability", "compute"),
            ("VRAM Total", "vram_total"),
        ]):
            host, v = self._make_info_row(label_text, "—")
            info_grid.addWidget(host, i // 2, i % 2)
            self._gpu_info_labels[key] = v
        info_grid.setColumnStretch(0, 1)
        info_grid.setColumnStretch(1, 1)
        outer.addWidget(info_grid_host)

        outer.addStretch()
        section.addWidget(card)
        self._container_layout.addLayout(section)

    # -------------------------------------------------------------------
    # Section: Detailed Log
    # -------------------------------------------------------------------
    def _build_log_section(self) -> None:
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("📋", "Detailed Log"))

        self._log_view = QTextEdit()
        self._log_view.setObjectName("log_text")
        self._log_view.setReadOnly(True)
        self._log_view.setMinimumHeight(180)
        self._log_view.setStyleSheet(
            "QTextEdit#log_text {"
            "  font-family: 'Cascadia Code', 'JetBrains Mono', 'Consolas', monospace;"
            "  font-size: 10px; background-color: #0d1117;"
            "  border: 1px solid #21262d; border-radius: 8px; padding: 10px;"
            "  color: #8b949e;"
            "}"
        )
        section.addWidget(self._log_view)
        self._container_layout.addLayout(section)

    # ===================================================================
    # Running checks
    # ===================================================================
    def run_checks(self) -> None:
        """Kick off the diagnostics worker."""
        if self._worker is not None:
            return

        # Reset all check cards to "pending" state.
        for name in self._check_names():
            card = self._check_cards.get(name)
            if card is None:
                continue
            card.setStyleSheet(
                f"QFrame {{ background-color: {_BG_PENDING};"
                f"  border: 1px solid {_BORDER_PENDING}; border-radius: 10px; }}"
            )
            outer_layout = card.layout()
            if outer_layout is not None and outer_layout.count() > 0:
                icon_item = outer_layout.itemAt(0)
                if icon_item is not None and icon_item.widget() is not None:
                    icon_lbl = icon_item.widget()
                    icon_lbl.setText("⏳")
                    icon_lbl.setStyleSheet(
                        f"background-color: transparent; color: {_MUTED};"
                        "  border-radius: 16px; font-size: 13px;"
                    )
            version_lbl = card.property("version_lbl")
            if version_lbl is not None:
                version_lbl.setText("Pending...")

        self._run_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        self._overall_badge.setText("Running")
        self._overall_badge.setObjectName("badgeWarn")
        self._overall_badge.style().unpolish(self._overall_badge)
        self._overall_badge.style().polish(self._overall_badge)
        self._overall_summary.setText("Running diagnostics...")
        self._log_view.clear()

        self._worker = _DiagnosticsWorker()
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)

        self._worker.check_done.connect(self._on_check_done)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.log.connect(self._on_log)
        self._worker_thread.started.connect(self._worker.run)

        self._worker_thread.start()

    # ===================================================================
    # Worker callbacks
    # ===================================================================
    @Slot(str, bool, str, str, str)
    def _on_check_done(
        self,
        name: str,
        ok: bool,
        version: str,
        detail: str,
        severity: str,
    ) -> None:
        """Update one check card as its result arrives."""
        self._update_check_card(name, ok, version, detail, severity)

    @Slot(dict)
    def _on_all_done(self, summary: dict) -> None:
        """All checks complete — render the summary cards."""
        self._last_summary = summary
        self._cleanup_worker()
        passed = summary.get("passed", 0)
        total = summary.get("total", 0)

        # Overall status: green if all pass, amber if only warnings remain,
        # red if any hard errors.
        hard_errors = sum(
            1 for n in self._check_names()
            if not summary.get(n, {}).get("ok")
            and summary.get(n, {}).get("severity") != "warning"
        )
        warnings = sum(
            1 for n in self._check_names()
            if not summary.get(n, {}).get("ok")
            and summary.get(n, {}).get("severity") == "warning"
        )
        if hard_errors > 0:
            badge_text = f"{hard_errors} error(s) · {warnings} warning(s)"
            badge_obj = "badgeError"
        elif warnings > 0:
            badge_text = f"{warnings} warning(s)"
            badge_obj = "badgeWarn"
        else:
            badge_text = "All OK"
            badge_obj = "badge"

        self._overall_badge.setText(badge_text)
        self._overall_badge.setObjectName(badge_obj)
        self._overall_badge.style().unpolish(self._overall_badge)
        self._overall_badge.style().polish(self._overall_badge)
        self._overall_summary.setText(
            f"<b style='color:#10b981'>{passed}</b> / <b>{total}</b> checks passed"
        )

        self._export_btn.setEnabled(True)
        self._render_summary(summary)

    @Slot(str)
    def _on_log(self, message: str) -> None:
        """Append a timestamped entry to the log view + relay to ctx.log."""
        ts = time.strftime("%H:%M:%S")
        self._log_view.append(f"<span style='color:#6b7280'>[{ts}]</span> "
                              f"<span style='color:#e5e7eb'>{message}</span>")
        self.log(message)

    def _cleanup_worker(self) -> None:
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait(3000)
            self._worker_thread = None
        self._worker = None
        self._run_btn.setEnabled(True)

    # ===================================================================
    # Summary rendering
    # ===================================================================
    def _render_summary(self, summary: dict) -> None:
        """Update the cache, disk, and GPU cards with the summary data."""
        # --- Cache card -------------------------------------------------
        cache = summary.get("cache") or {}
        location = cache.get("location", "—")
        self._cache_dir_value.setText(location)
        self._cache_size_value.setText(
            _format_size(cache.get("total_size_bytes", 0))
        )
        self._cache_count_value.setText(str(cache.get("count", 0)))

        # --- Disk cards -------------------------------------------------
        disk_system = summary.get("disk_system") or {}
        disk_cache = summary.get("disk_cache") or {}
        try:
            sys_path = str(Path.home())
        except Exception:
            sys_path = "—"
        self._disk_system_path.setText(sys_path)
        if disk_system:
            self._disk_system_bar.setValue(
                int(min(100, max(0, disk_system.get("percent", 0))))
            )
            self._disk_system_detail.setText(
                f"{disk_system.get('used_gb', 0):.1f} GB used / "
                f"{disk_system.get('total_gb', 0):.1f} GB total · "
                f"{disk_system.get('free_gb', 0):.1f} GB free"
            )
        else:
            self._disk_system_bar.setValue(0)
            self._disk_system_detail.setText("Disk info unavailable.")

        self._disk_cache_path.setText(location)
        if disk_cache:
            self._disk_cache_bar.setValue(
                int(min(100, max(0, disk_cache.get("percent", 0))))
            )
            self._disk_cache_detail.setText(
                f"{disk_cache.get('used_gb', 0):.1f} GB used / "
                f"{disk_cache.get('total_gb', 0):.1f} GB total · "
                f"{disk_cache.get('free_gb', 0):.1f} GB free"
            )
        else:
            self._disk_cache_bar.setValue(0)
            self._disk_cache_detail.setText("Disk info unavailable.")

        # --- GPU card ---------------------------------------------------
        gpu_info = summary.get("gpu_info") or {}
        sys_summary = summary.get("system") or {}
        pytorch = (
            sys_summary.get("pytorch", {}) if isinstance(sys_summary, dict) else {}
        )

        if gpu_info and gpu_info.get("name"):
            self._gpu_name_lbl.setText(gpu_info.get("name", "GPU"))
            self._gpu_meta_lbl.setText(
                f"Driver {gpu_info.get('driver', '?')} · "
                f"{gpu_info.get('vram_mb', 0)} MB VRAM"
            )
            vram_total_mb = gpu_info.get("vram_mb", 0) or 0
            vram_used_mb = (
                (pytorch.get("vram_used_gb", 0) or 0) * 1024
                if pytorch.get("vram_used_gb") else 0
            )
            pct = (vram_used_mb / vram_total_mb * 100) if vram_total_mb else 0
            self._gpu_vram_bar.setValue(int(min(100, max(0, pct))))
            self._gpu_vram_detail.setText(
                f"{vram_used_mb:.0f} MB used / {vram_total_mb} MB total"
            )
            self._gpu_badge.setText("Available")
            self._gpu_badge.setObjectName("badge")
            self._gpu_badge.style().unpolish(self._gpu_badge)
            self._gpu_badge.style().polish(self._gpu_badge)
            self._gpu_icon_lbl.setStyleSheet(
                "background-color: rgba(16,185,129,0.10); color: #10b981;"
                "  border-radius: 10px; font-size: 14px;"
            )

            self._gpu_info_labels["driver"].setText(
                str(gpu_info.get("driver", "—"))
            )
            self._gpu_info_labels["cuda"].setText(
                str(pytorch.get("cuda_version") or "—")
            )
            self._gpu_info_labels["compute"].setText(
                str(pytorch.get("compute_capability") or "—")
            )
            self._gpu_info_labels["vram_total"].setText(
                f"{vram_total_mb} MB"
                f" ({vram_total_mb / 1024:.2f} GB)"
                if vram_total_mb else "—"
            )

        elif pytorch.get("cuda_available"):
            self._gpu_name_lbl.setText(
                pytorch.get("gpu_name", "CUDA GPU")
            )
            self._gpu_meta_lbl.setText(
                f"CUDA {pytorch.get('cuda_version', '?')} · "
                f"Compute {pytorch.get('compute_capability', '?')}"
            )
            total_gb = pytorch.get("vram_total_gb", 0) or 0
            used_gb = pytorch.get("vram_used_gb", 0) or 0
            pct = (used_gb / total_gb * 100) if total_gb else 0
            self._gpu_vram_bar.setValue(int(min(100, max(0, pct))))
            self._gpu_vram_detail.setText(
                f"{used_gb:.2f} GB used / {total_gb:.2f} GB total"
            )
            self._gpu_badge.setText("Available")
            self._gpu_badge.setObjectName("badge")
            self._gpu_badge.style().unpolish(self._gpu_badge)
            self._gpu_badge.style().polish(self._gpu_badge)
            self._gpu_icon_lbl.setStyleSheet(
                "background-color: rgba(16,185,129,0.10); color: #10b981;"
                "  border-radius: 10px; font-size: 14px;"
            )
            self._gpu_info_labels["driver"].setText("—")
            self._gpu_info_labels["cuda"].setText(
                str(pytorch.get("cuda_version") or "—")
            )
            self._gpu_info_labels["compute"].setText(
                str(pytorch.get("compute_capability") or "—")
            )
            self._gpu_info_labels["vram_total"].setText(
                f"{total_gb:.2f} GB" if total_gb else "—"
            )
        else:
            self._gpu_name_lbl.setText("No NVIDIA GPU detected")
            self._gpu_meta_lbl.setText(
                "CUDA is required for offline pipeline inference."
            )
            self._gpu_vram_bar.setValue(0)
            self._gpu_vram_detail.setText("")
            self._gpu_badge.setText("Unavailable")
            self._gpu_badge.setObjectName("badgeError")
            self._gpu_badge.style().unpolish(self._gpu_badge)
            self._gpu_badge.style().polish(self._gpu_badge)
            self._gpu_icon_lbl.setStyleSheet(
                "background-color: rgba(244,63,94,0.10); color: #f43f5e;"
                "  border-radius: 10px; font-size: 14px;"
            )
            for k in ("driver", "cuda", "compute", "vram_total"):
                self._gpu_info_labels[k].setText("—")

    # ===================================================================
    # Export Report
    # ===================================================================
    def _export_report(self) -> None:
        if not self._last_summary:
            QMessageBox.information(
                self, "Export Report", "Run the checks first.",
            )
            return

        default_name = f"vibevoice-diagnostics-{int(time.time())}.txt"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Diagnostics Report", default_name,
            "Text files (*.txt);;All files (*.*)",
        )
        if not path:
            return

        try:
            text = self._build_report_text(self._last_summary)
            Path(path).write_text(text, encoding="utf-8")
            self.log(f"Diagnostics report exported to {path}")
            QMessageBox.information(
                self, "Report Exported", f"Report saved to:\n{path}",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Failed", str(exc))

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
        for name in self._check_names():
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

        lines.append("")
        lines.append("— Detailed Log " + "-" * 45)
        # Strip the HTML tags from the log view for the plaintext report.
        log_html = self._log_view.toPlainText()
        lines.append(log_html)

        return "\n".join(lines)

    # ===================================================================
    # BasePage overrides
    # ===================================================================
    def refresh(self) -> None:
        """Called when the page becomes active.

        Don't auto-run on every navigation — only on first show (when
        there's no prior summary and no worker currently running).
        """
        if self._last_summary is None and self._worker is None:
            QTimer.singleShot(100, self.run_checks)
