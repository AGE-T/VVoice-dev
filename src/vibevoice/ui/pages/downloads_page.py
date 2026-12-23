"""
VibeVoice Studio — Downloads Page (Pipeline Components)

List every component the pipeline needs (VAD, ASR, Alignment, Speaker,
Export) with its cache status, kick off downloads on a background thread
(so the UI never freezes), show cache size, and emit log lines to an
embedded log view.

Layout
------
1. Page header — "Downloads" / "Manage model downloads and pipeline caches"
2. Cache Info card — total cache size, cache location, "Clear Cache" +
   "Recalculate" buttons.
3. Pipeline Components section — vertical list of component rows:
        [stage icon] [name + size + status badge]
        [progress bar if downloading]
        [action button]
   Each row covers one pipeline component (since V2.3 — primary + alt ASR):
        - Whisper Large V3 Turbo (~1.5 GB)        ASR engine (CTranslate2, primary)
        - CrisperWhisper 2.0 Large (~2 GB)        ASR engine alt (verbatim/intended)
        - Silero VAD (~10 MB)                      VAD engine (from torch.hub)
        - Pyannote 3.1 (~30 MB + segmentation)     speaker diarization (needs HF token)
4. Download Log — timestamped monospace log of download events.

Status icons:
    OK cached & ready
    download in progress (also shows live %)
    auto-loaded (no manual download needed — Silero VAD, export)
    requires HF token
    not downloaded yet

V2.3 (CrisperWhisper-Engine): the CrisperWhisper component downloads via the
standard HuggingFace path (no special CT2 cache or engine-loader hook).
The user installs the `crisperwhisper` PyPI package separately — the model
weights download is independent of the runtime package install.
"""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QProgressBar, QTextEdit, QVBoxLayout, QWidget,
)

from .base_page import BasePage
from ...asr.models import get_all_models, get_available_models
from ...downloaders.huggingface_downloader import (
    download_model, get_model_path, get_models_dir, get_hf_token,
    has_hf_token, is_model_cached,
)


def _is_ct2_cached() -> bool:
    """Check if the faster-whisper CT2 model is cached.

    faster-whisper downloads to a SEPARATE cache dir (models_ct2) via
    CTranslate2's own downloader — NOT the HF cache (models) that
    ``is_model_cached()`` checks. This function checks the CT2 dir.
    """
    import os
    from pathlib import Path
    cache_dir = (
        Path(os.environ.get("APPDATA", str(Path.home())))
        / "VibeVoiceStudio"
        / "models_ct2"
    )
    if not cache_dir.exists():
        return False
    # The CT2 cache contains model files (model.bin, config.json, etc.)
    # Check if any subdirectory has a model.bin (the main weights file)
    for root, _dirs, files in os.walk(cache_dir):
        if "model.bin" in files or "model.safetensors" in files:
            return True
    return False


def _is_crisperwhisper_cached() -> bool:
    """Check if the CrisperWhisper model is cached.

    CrisperWhisper caches to ``~/.cache/crisperwhisper/`` (CT2 conversions)
    AND the standard HF cache (transformers backend downloads). We check
    both, because either one is enough to use the model — the standard
    ``is_model_cached()`` helper only checks the HF cache, which can cause
    the Downloads page to show "Not downloaded" even when CrisperWhisper
    is fully cached via its own conversion cache.
    """
    import os
    from pathlib import Path

    # 1. Check the CrisperWhisper-specific cache (~/.cache/crisperwhisper/)
    #    This is where ct2-converted models are stored.
    cw_cache = Path.home() / ".cache" / "crisperwhisper"
    if cw_cache.exists():
        for root, _dirs, files in os.walk(cw_cache):
            if "model.bin" in files or "model.safetensors" in files:
                return True

    # 2. Check the standard HF cache (transformers backend downloads).
    #    The standard is_model_cached() helper handles this.
    try:
        from ...downloaders.huggingface_downloader import is_model_cached
        if is_model_cached("nyralabs/CrisperWhisper2.0_large"):
            return True
    except Exception:
        pass

    return False


# ---------------------------------------------------------------------------
# Color palette (mirrors the rest of the app)
# ---------------------------------------------------------------------------
_EMERALD = "#10b981"
_SKY = "#60a5fa"
_AMBER = "#fbbf24"
_ROSE = "#f43f5e"
_MUTED = "#8b949e"


# ---------------------------------------------------------------------------
# Pipeline components metadata
# ---------------------------------------------------------------------------
# Each entry describes one pipeline component the user may need to download.
# V2.1 architecture: Silero VAD → faster-whisper CT2 → Pyannote 3.1
# (wav2vec2 alignment was removed in M3 — faster-whisper provides word
# timestamps natively. MOSS was removed in V2.1.)
#
# `repo_id`     : HuggingFace repo (when downloadable through our worker).
# `torch_hub`   : True if the model is loaded via torch.hub (no manual DL).
# `needs_token` : True if a HuggingFace token is required.
# `builtin`     : True if the component is built into the app (no download).
# `ct2_cache`   : True if the model uses the CTranslate2 cache dir (models_ct2)
#                 instead of the HF cache (models). The download button calls
#                 the engine's load() which triggers the CT2 download.
# `load_via_engine`: True if the download is triggered by loading the pipeline
#                 engine (not by a direct HF download). Used for faster-whisper
#                 which uses CTranslate2's own downloader.
_PIPELINE_COMPONENTS = [
    {
        "key": "whisper",
        "stage": "ASR",
        "icon": "🎙️",
        "name": "Faster-Whisper Large V3 Turbo (CT2)",
        "size_label": "~1.5 GB",
        "engine_label": "ASR engine (CTranslate2 INT8, primary)",
        "repo_id": "deepdml/faster-whisper-large-v3-turbo-ct2",
        "torch_hub": False,
        "needs_token": False,
        "builtin": False,
        "ct2_cache": True,
        "load_via_engine": True,
    },
    # V2.3 (CrisperWhisper-Engine): alternative ASR engine. Downloads via the
    # standard HuggingFace path (no CT2 cache / engine-loader hook needed).
    # The user must also `pip install crisperwhisper[transformers]` to actually
    # use it — that's surfaced by the Diagnostics page's CrisperWhisper check.
    {
        "key": "crisper_whisper",
        "stage": "ASR (alt)",
        "icon": "✨",
        "name": "CrisperWhisper 2.0 Large",
        "size_label": "~2 GB",
        "engine_label": "Alternative ASR engine (verbatim/intended modes)",
        "repo_id": "nyralabs/CrisperWhisper2.0_large",
        "torch_hub": False,
        "needs_token": False,
        "builtin": False,
    },
    {
        "key": "silero",
        "stage": "VAD",
        "icon": "🎯",
        "name": "Silero VAD",
        "size_label": "~10 MB",
        "engine_label": "VAD engine (auto-loaded from torch.hub)",
        "repo_id": "snakers4/silero-vad",
        "torch_hub": True,
        "needs_token": False,
        "builtin": False,
    },
    {
        "key": "pyannote",
        "stage": "Speaker",
        "icon": "👥",
        "name": "Pyannote 3.1",
        "size_label": "~30 MB + segmentation",
        "engine_label": "Speaker diarization (requires HF token)",
        "repo_id": "pyannote/speaker-diarization-3.1",
        "torch_hub": False,
        "needs_token": True,
        "builtin": False,
    },
]


def _fmt_bytes(n: int) -> str:
    """Human-readable byte size."""
    if n <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    f = float(n)
    for u in units:
        if f < 1024 or u == units[-1]:
            return f"{f:.1f} {u}"
        f /= 1024
    return f"{f:.1f} TB"


def _is_silero_cached() -> bool:
    """Check whether Silero VAD is cached in the torch.hub directory."""
    try:
        import torch  # type: ignore
        hub_dir = Path(torch.hub.get_dir())
    except Exception:
        return False
    # torch.hub stores the repo as `snakers4_silero-vad_master` (or similar).
    candidates = list(hub_dir.glob("snakers4_silero-vad*"))
    return any(p.exists() and any(p.iterdir()) for p in candidates)


# ---------------------------------------------------------------------------
# Background download worker. Runs `download_model` (which is async) on a
# dedicated QThread with its own event loop.
# ---------------------------------------------------------------------------
class _DownloadWorker(QObject):
    progress = Signal(str, float)           # repo_id, percent 0–100
    finished = Signal(str, bool, str)       # repo_id, success, message
    log = Signal(str)

    def __init__(self, repo_id: str):
        super().__init__()
        self._repo_id = repo_id
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        self.log.emit(f"⬇  Starting download: {self._repo_id}")
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)

            def on_progress(p: float) -> None:
                if self._cancel:
                    raise RuntimeError("cancelled by user")
                self.progress.emit(self._repo_id, float(p))

            loop.run_until_complete(
                download_model(self._repo_id, on_progress=on_progress)
            )
            self.finished.emit(self._repo_id, True, "Download complete")
        except Exception as e:
            self.finished.emit(self._repo_id, False, str(e))
        finally:
            loop.close()


class _CT2DownloadWorker(QObject):
    """Downloads the faster-whisper CT2 model by loading the engine.

    CTranslate2 uses its own downloader (not huggingface_hub), so the standard
    _DownloadWorker doesn't work for the CT2 model. This worker calls
    FasterWhisperAsrEngine.load() which triggers the CT2 download.
    """
    finished = Signal(str, bool, str)       # repo_id, success, message
    log = Signal(str)

    def __init__(self, repo_id: str):
        super().__init__()
        self._repo_id = repo_id

    def run(self) -> None:
        from ...pipeline.adapters.faster_whisper_asr_engine import FasterWhisperAsrEngine
        try:
            self.log.emit("Loading CT2 model (downloads if not cached)…")
            engine = FasterWhisperAsrEngine()
            engine.initialize()
            engine.load()
            self.finished.emit(self._repo_id, True, "Download complete")
        except Exception as e:
            self.finished.emit(self._repo_id, False, str(e))


# ---------------------------------------------------------------------------
# Downloads page
# ---------------------------------------------------------------------------
class DownloadsPage(BasePage):
    """Download, verify, and manage cached pipeline components."""

    def __init__(self, ctx):
        super().__init__(ctx, "Downloads",
                         "Manage model downloads and pipeline caches")

        self._workers: dict[str, _DownloadWorker] = {}
        self._threads: dict[str, QThread] = {}
        self._component_rows: dict[str, dict] = {}  # key -> {row frame, badge, progress, button}

        # Cache summary card (top)
        self.content_layout.addWidget(self._build_cache_card())

        # Pipeline components section
        self.content_layout.addWidget(self._build_pipeline_components())

        # Download log
        log_group = QGroupBox("Download Log")
        log_layout = QVBoxLayout(log_group)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setStyleSheet(
            "background-color: #161b22; color: #8b949e; "
            "font-family: 'Cascadia Code','Consolas',monospace; font-size: 10px;"
        )
        self._log.setFixedHeight(140)
        log_layout.addWidget(self._log)
        self.content_layout.addWidget(log_group)

        self.refresh()

    # ----- Cache summary card ----------------------------------------------
    def _build_cache_card(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 12)

        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("Model Cache")
        title.setStyleSheet(
            f"font-weight: bold; font-size: 10px; color: {_EMERALD};"
            "background: transparent;"
        )
        col.addWidget(title)
        self._cache_dir_label = QLabel("—")
        self._cache_dir_label.setStyleSheet(
            "color: #8b949e; font-family: 'Cascadia Code','Consolas',monospace;"
            "font-size: 10px; background: transparent;"
        )
        self._cache_dir_label.setWordWrap(True)
        col.addWidget(self._cache_dir_label)
        layout.addLayout(col, 1)

        self._cache_size_label = QLabel("Calculating...")
        self._cache_size_label.setStyleSheet(
            "color: #c9d1d9; font-weight: bold; font-size: 12px; background: transparent;"
        )
        layout.addWidget(self._cache_size_label)

        self._refresh_cache_btn = QPushButton("🔄  Recalculate")
        self._refresh_cache_btn.setObjectName("quickAction")
        self._refresh_cache_btn.setCursor(Qt.PointingHandCursor)
        self._refresh_cache_btn.clicked.connect(self._refresh_cache_size)
        layout.addWidget(self._refresh_cache_btn)

        self._clear_cache_btn = QPushButton("🗑  Clear Cache")
        self._clear_cache_btn.setCursor(Qt.PointingHandCursor)
        self._clear_cache_btn.setStyleSheet(
            "QPushButton { background-color: #7f1d1d; color: #fecaca;"
            "  border: 1px solid #991b1b; border-radius: 8px; padding: 8px 14px;"
            "  font-weight: 500; font-size: 10px; }"
            "QPushButton:hover { background-color: #991b1b; }"
            "QPushButton:disabled { background-color: #2a1515; color: #484848;"
            "  border-color: #2a1515; }"
        )
        self._clear_cache_btn.clicked.connect(self._confirm_clear_cache)
        layout.addWidget(self._clear_cache_btn)
        return frame

    # ----- Pipeline components section ------------------------------------
    def _build_pipeline_components(self) -> QWidget:
        """Build the vertical list of pipeline component rows."""
        section_host = QWidget()
        section_layout = QVBoxLayout(section_host)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(10)

        section_layout.addWidget(self.make_section_title("🔗", "Pipeline Components"))

        for comp in _PIPELINE_COMPONENTS:
            row = self._make_component_row(comp)
            section_layout.addWidget(row)
            # Stash widget refs so we can update them in _refresh_component_status.
            self._component_rows[comp["key"]] = row

        section_layout.addStretch()
        return section_host

    def _make_component_row(self, comp: dict) -> QFrame:
        """Build one component row.

        Layout (vertical):
          Row 1: [stage icon] [name + size] [status badge] [action button]
          Row 2: [progress bar — visible only while downloading]
        """
        frame = QFrame()
        frame.setObjectName("card")
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(8)

        # --- Row 1 ---
        top = QHBoxLayout()
        top.setSpacing(12)
        top.setContentsMargins(0, 0, 0, 0)

        # Stage icon
        icon_lbl = QLabel(comp["icon"])
        icon_lbl.setFixedSize(36, 36)
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setStyleSheet(
            f"background-color: rgba(16,185,129,0.10); color: {_EMERALD};"
            "  border-radius: 8px; font-size: 14px;"
        )
        top.addWidget(icon_lbl, 0, Qt.AlignVCenter)

        # Name + engine label column
        name_col = QVBoxLayout()
        name_col.setSpacing(2)
        name_col.setContentsMargins(0, 0, 0, 0)

        stage_tag = QLabel(comp["stage"].upper())
        stage_tag.setStyleSheet(
            f"color: {_MUTED}; font-size: 8px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent;"
        )
        name_col.addWidget(stage_tag)

        name_lbl = QLabel(comp["name"])
        name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 12px; font-weight: 700; background: transparent;"
        )
        name_col.addWidget(name_lbl)

        engine_lbl = QLabel(comp["engine_label"])
        engine_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        engine_lbl.setWordWrap(True)
        name_col.addWidget(engine_lbl)
        top.addLayout(name_col, 1)

        # Size badge
        size_badge = QLabel(comp["size_label"])
        size_badge.setObjectName("badgeMuted")
        size_badge.setAlignment(Qt.AlignCenter)
        top.addWidget(size_badge, 0, Qt.AlignVCenter)

        # Status badge — updated dynamically
        status_badge = QLabel("...")
        status_badge.setObjectName("badgeMuted")
        status_badge.setAlignment(Qt.AlignCenter)
        top.addWidget(status_badge, 0, Qt.AlignVCenter)

        # Action button
        action_btn = QPushButton("Download")
        action_btn.setObjectName("quickAction")
        action_btn.setCursor(Qt.PointingHandCursor)
        action_btn.setStyleSheet(
            "QPushButton { background-color: #21262d; color: #e5e7eb;"
            "  border: 1px solid #30363d; border-radius: 8px; padding: 6px 14px;"
            "  font-weight: 500; font-size: 10px; min-height: 24px; }"
            "QPushButton:hover { background-color: #30363d; border-color: #484f58; }"
            "QPushButton:disabled { background-color: #161b22; color: #484858;"
            "  border-color: #21262d; }"
        )
        action_btn.clicked.connect(
            lambda checked=False, c=comp: self._on_action_clicked(c)
        )
        top.addWidget(action_btn, 0, Qt.AlignVCenter)

        outer.addLayout(top)

        # --- Progress bar (hidden by default) ---
        progress = QProgressBar()
        progress.setRange(0, 100)
        progress.setValue(0)
        progress.setTextVisible(False)
        progress.setFixedHeight(4)
        progress.setStyleSheet(
            "QProgressBar { background-color: #21262d; border: none;"
            "  border-radius: 2px; }"
            "QProgressBar::chunk { background-color: #10b981; border-radius: 2px; }"
        )
        progress.setVisible(False)
        outer.addWidget(progress)

        # Stash internal refs onto the frame for later updates.
        frame.setProperty("status_badge", status_badge)
        frame.setProperty("action_btn", action_btn)
        frame.setProperty("progress", progress)
        frame.setProperty("comp", comp)
        return frame

    # ----- Loading the rows -------------------------------------------------
    def refresh(self) -> None:
        """Re-evaluate every component's cache status."""
        for comp in _PIPELINE_COMPONENTS:
            self._refresh_component_status(comp)
        self._refresh_cache_size()
        n_models = len(get_available_models())
        self.log(f"Loaded {len(_PIPELINE_COMPONENTS)} pipeline components "
                 f"({n_models} ASR models available)")

    def _refresh_component_status(self, comp: dict) -> None:
        """Update one row's status badge + action button based on cache state."""
        row = self._component_rows.get(comp["key"])
        if row is None:
            return
        status_badge = row.property("status_badge")
        action_btn = row.property("action_btn")
        if status_badge is None or action_btn is None:
            return

        # --- Built-in (Export, etc.) ---
        if comp.get("builtin"):
            self._set_badge(status_badge, "Built-in", "badge")
            action_btn.setEnabled(False)
            action_btn.setText("—")
            return

        # --- Silero VAD (torch.hub) ---
        if comp.get("torch_hub"):
            if _is_silero_cached():
                self._set_badge(status_badge, "Cached (torch.hub)", "badge")
            else:
                self._set_badge(status_badge, "Auto-loads on first run", "badgeMuted")
            action_btn.setEnabled(False)
            action_btn.setText("Auto")
            return

        # --- Download in progress? ---
        repo_id = comp.get("repo_id", "")
        if repo_id and repo_id in self._workers:
            self._set_badge(status_badge, "Downloading...", "badgeWarn")
            action_btn.setEnabled(False)
            action_btn.setText("Downloading...")
            return

        # --- CT2 cache check (faster-whisper uses a separate cache dir) ---
        if comp.get("ct2_cache") or comp.get("load_via_engine"):
            if _is_ct2_cached():
                self._set_badge(status_badge, "Downloaded (CT2)", "badge")
                action_btn.setEnabled(True)
                action_btn.setText("Re-download")
                return
            # Not cached — show "Download" button that loads via the engine
            self._set_badge(status_badge, "Not downloaded", "badgeWarn")
            action_btn.setEnabled(True)
            action_btn.setText("Download")
            return

        # --- CrisperWhisper: package check FIRST, then cache check ---
        # CrisperWhisper needs BOTH the Python package (pip install) AND the
        # model download. If the package isn't installed, show "Install Package"
        # instead of "Download" — downloading the model without the package is
        # useless (the engine can't load).
        if comp.get("key") == "crisper_whisper":
            # Check if the crisperwhisper Python package is installed
            pkg_installed = False
            try:
                import crisperwhisper  # noqa: F401
                pkg_installed = True
            except ImportError:
                pass

            if not pkg_installed:
                self._set_badge(status_badge, "Package not installed", "badgeWarn")
                action_btn.setEnabled(True)
                action_btn.setText("Install Package")
                return

            # Package is installed — now check if the model is cached
            if _is_crisperwhisper_cached():
                self._set_badge(status_badge, "Ready", "badge")
                action_btn.setEnabled(True)
                action_btn.setText("Re-download")
                return
            # Package installed but model not cached — download the model
            self._set_badge(status_badge, "Package installed — download model", "badgeWarn")
            action_btn.setEnabled(True)
            action_btn.setText("Download Model")
            return

        # --- HF cache check ---
        if not repo_id:
            self._set_badge(status_badge, "Unknown", "badgeMuted")
            action_btn.setEnabled(False)
            return

        if is_model_cached(repo_id):
            self._set_badge(status_badge, "Downloaded", "badge")
            action_btn.setEnabled(True)
            action_btn.setText("Re-download")
            return

        # --- Needs token? ---
        if comp.get("needs_token") and not has_hf_token():
            self._set_badge(status_badge, "Needs HF token", "badgeWarn")
            action_btn.setEnabled(False)
            action_btn.setText("Set token")
            return

        # --- Not downloaded ---
        self._set_badge(status_badge, "Not downloaded", "badgeMuted")
        action_btn.setEnabled(True)
        action_btn.setText("Download")

    def _set_badge(self, badge: QLabel, text: str, obj_name: str) -> None:
        """Update a badge label's text + objectName (re-polishes the QSS)."""
        badge.setText(text)
        badge.setObjectName(obj_name)
        badge.style().unpolish(badge)
        badge.style().polish(badge)

    # ----- Cache size ------------------------------------------------------
    def _refresh_cache_size(self) -> None:
        try:
            d = get_models_dir()
            self._cache_dir_label.setText(f"📁  {d}")
            total = 0
            for root, _dirs, files in os.walk(d):
                for f in files:
                    try:
                        total += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            self._cache_size_label.setText(_fmt_bytes(total))
        except Exception as e:
            self._cache_dir_label.setText(f"Error: {e}")
            self._cache_size_label.setText("—")

    def _confirm_clear_cache(self) -> None:
        """Confirm before deleting the entire model cache directory."""
        try:
            d = get_models_dir()
        except Exception as exc:
            QMessageBox.warning(self, "Clear Cache", f"Cannot find cache dir: {exc}")
            return
        reply = QMessageBox.warning(
            self, "Clear Cache",
            f"Delete ALL cached model files in:\n{d}\n\n"
            "This removes Whisper, wav2vec2, and Pyannote caches. "
            "They will be re-downloaded on next pipeline run.\n\n"
            "Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        try:
            # Stop any active downloads first.
            for repo_id, worker in list(self._workers.items()):
                try:
                    worker.cancel()
                except Exception:
                    pass
            # Wipe the contents of the cache dir (but keep the dir itself).
            if d.exists():
                for entry in d.iterdir():
                    try:
                        if entry.is_dir() and not entry.is_symlink():
                            shutil.rmtree(entry, ignore_errors=True)
                        else:
                            entry.unlink(missing_ok=True)
                    except Exception:
                        pass
            self.log("Cache cleared.")
            self._log.append("🗑  Cache directory cleared.")
        except Exception as exc:
            QMessageBox.critical(self, "Clear Cache Failed", str(exc))
            return
        self.refresh()

    # ----- Action button handler ------------------------------------------
    def _on_action_clicked(self, comp: dict) -> None:
        """Handle a component row's action button click."""
        repo_id = comp.get("repo_id", "")
        if not repo_id or comp.get("torch_hub") or comp.get("builtin"):
            return
        if repo_id in self._workers:
            self._log.append(f"⚠  Already downloading: {repo_id}")
            return

        # --- faster-whisper CT2: download via the engine loader ---
        # CTranslate2 uses its own downloader (not huggingface_hub), so we
        # trigger the engine's load() which downloads to models_ct2/.
        if comp.get("load_via_engine"):
            self._download_via_engine(comp)
            return

        # --- CrisperWhisper: package install vs model download ---
        # If the crisperwhisper Python package isn't installed, the "Install
        # Package" button runs pip in the venv. If the package IS installed
        # but the model isn't cached, the "Download Model" button downloads
        # the model via HuggingFace (standard download path).
        if comp.get("key") == "crisper_whisper":
            try:
                import crisperwhisper  # noqa: F401
                pkg_ok = True
            except ImportError:
                pkg_ok = False

            if not pkg_ok:
                # Package not installed — run pip install
                self._install_crisperwhisper_package(comp)
                return
            # Package installed — fall through to the standard HF download
            # path below (the model needs to be downloaded via huggingface_hub)

        # --- Re-download confirmation (HF cache components) ---
        if is_model_cached(repo_id):
            # Re-download: confirm first.
            reply = QMessageBox.question(
                self, "Re-download",
                f"'{comp['name']}' is already cached. Re-download anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            # Wipe the existing cache so download_model actually re-fetches.
            try:
                p = get_model_path(repo_id)
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
            except Exception:
                pass
        if comp.get("needs_token") and not has_hf_token():
            QMessageBox.warning(
                self, "HuggingFace token required",
                f"'{comp['name']}' requires a HuggingFace token.\n\n"
                "Save a token via Settings → Storage → HuggingFace Token "
                "before downloading.",
            )
            return
        self._start_download(comp)

    # ----- Download orchestration -----------------------------------------
    def _start_download(self, comp: dict) -> None:
        repo_id = comp["repo_id"]
        if not repo_id:
            return
        if repo_id in self._workers:
            self._log.append(f"⚠  Already downloading: {repo_id}")
            return

        worker = _DownloadWorker(repo_id)
        thread = QThread()
        worker.moveToThread(thread)
        worker.log.connect(self._log.append)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_finished)
        thread.started.connect(worker.run)
        thread.start()

        self._workers[repo_id] = worker
        self._threads[repo_id] = thread
        # Show the progress bar for this row + flip button to disabled.
        row = self._component_rows.get(comp["key"])
        if row is not None:
            progress = row.property("progress")
            if progress is not None:
                progress.setVisible(True)
                progress.setValue(0)
        self._refresh_component_status(comp)
        self.log(f"Started download: {repo_id}")

    def _download_via_engine(self, comp: dict) -> None:
        """Download faster-whisper CT2 model by triggering the engine loader.

        CTranslate2 uses its own downloader (not huggingface_hub), so the
        standard _DownloadWorker doesn't work. Instead we call the
        FasterWhisperAsrEngine.load() on a background thread, which
        downloads the model to models_ct2/ via CTranslate2's loader.

        Thread safety: uses the proper Qt signal-chain cleanup pattern:
        - worker.finished → thread.quit (stop the event loop)
        - worker.finished → worker.deleteLater (clean up worker)
        - thread.finished → thread.deleteLater (clean up thread)
        The _on_finished handler updates the UI but does NOT manually
        quit/wait the thread — the signal chain handles it safely.
        """
        repo_id = comp["repo_id"]
        if repo_id in self._workers:
            self._log.append(f"⚠  Already downloading: {repo_id}")
            return

        # Re-download confirmation for CT2 model
        if _is_ct2_cached():
            reply = QMessageBox.question(
                self, "Re-download",
                f"'{comp['name']}' is already cached (CT2). Re-download anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            # Wipe the CT2 cache so the engine re-downloads
            import os
            import shutil
            from pathlib import Path
            cache_dir = (
                Path(os.environ.get("APPDATA", str(Path.home())))
                / "VibeVoiceStudio" / "models_ct2"
            )
            if cache_dir.exists():
                shutil.rmtree(cache_dir, ignore_errors=True)
                self._log.append(f"🗑  Cleared CT2 cache: {cache_dir}")

        self._log.append(f"⬇  Downloading {comp['name']} via engine loader…")
        self.log(f"Started CT2 download: {repo_id}")

        worker = _CT2DownloadWorker(repo_id)
        thread = QThread()
        worker.moveToThread(thread)

        # Signal chain for safe cleanup (the Qt-recommended pattern):
        # When the worker finishes, tell the thread to quit and schedule
        # the worker for deletion. When the thread finishes, schedule it
        # for deletion too. This avoids "Destroyed while thread is still
        # running" crashes.
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)

        # Connect UI update handlers
        worker.log.connect(self._log.append)
        worker.finished.connect(
            lambda ok, msg: self._on_ct2_finished(repo_id, ok, msg)
        )

        # Keep references so Python GC doesn't collect them prematurely.
        # They'll be removed in _on_ct2_finished (which runs BEFORE
        # thread.quit/deleteLater due to connection order).
        self._workers[repo_id] = worker
        self._threads[repo_id] = thread

        thread.start()

        # Show progress bar
        row = self._component_rows.get(comp["key"])
        if row is not None:
            progress = row.property("progress")
            if progress is not None:
                progress.setVisible(True)
                progress.setValue(0)
        self._refresh_component_status(comp)

    def _install_crisperwhisper_package(self, comp: dict) -> None:
        """Install the crisperwhisper Python package via pip in the venv.

        Runs pip install as a subprocess on a background thread, then refreshes
        the Downloads page status. The user sees progress in the log panel.
        """
        import sys
        from PySide6.QtCore import QThread, QObject, Signal

        # Find the venv python executable (same one running the app)
        python_exe = sys.executable

        self._log.append(f"⬇  Installing crisperwhisper[transformers] via {python_exe}…")
        self.log("Installing CrisperWhisper package…")

        class _PipWorker(QObject):
            log = Signal(str)
            finished = Signal(bool, str)

            def __init__(self, exe):
                super().__init__()
                self._exe = exe

            def run(self):
                import subprocess
                try:
                    self.log.emit("Running: pip install crisperwhisper[transformers]")
                    result = subprocess.run(
                        [self._exe, "-m", "pip", "install", "crisperwhisper[transformers]"],
                        capture_output=True, text=True, timeout=300,
                    )
                    if result.returncode == 0:
                        self.log.emit("✅ pip install succeeded")
                        # Log last 5 lines of stdout for visibility
                        for line in result.stdout.strip().split("\n")[-5:]:
                            if line.strip():
                                self.log.emit(f"  {line.strip()}")
                        self.finished.emit(True, "Package installed successfully")
                    else:
                        self.log.emit(f"❌ pip install failed (exit code {result.returncode})")
                        # Log last 10 lines of stderr for debugging
                        for line in result.stderr.strip().split("\n")[-10:]:
                            if line.strip():
                                self.log.emit(f"  {line.strip()}")
                        self.finished.emit(False, f"pip install failed (exit code {result.returncode})")
                except subprocess.TimeoutExpired:
                    self.finished.emit(False, "pip install timed out (300s)")
                except Exception as e:
                    self.finished.emit(False, str(e))

        worker = _PipWorker(python_exe)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.log.connect(self._log.append)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        worker.finished.connect(self._on_cw_package_installed)
        thread.start()

        # Keep references (cleaned up via deleteLater)
        self._workers["crisper_whisper_pkg"] = worker
        self._threads["crisper_whisper_pkg"] = thread

    @Slot(bool, str)
    def _on_cw_package_installed(self, success: bool, message: str) -> None:
        """Handle CrisperWhisper package install completion."""
        self._workers.pop("crisper_whisper_pkg", None)
        self._threads.pop("crisper_whisper_pkg", None)
        if success:
            self._log.append(f"✅  {message}")
            self.log("CrisperWhisper package installed. You can now use the CrisperWhisper engine.")
        else:
            self._log.append(f"❌  {message}")
            self.log(f"CrisperWhisper package install failed: {message}")
        # Refresh the component status (will now show "Download Model" if
        # the package was installed, or re-show "Install Package" if it failed)
        self.refresh()

    @Slot(str, bool, str)
    def _on_ct2_finished(self, repo_id: str, success: bool, message: str) -> None:
        """Handle CT2 download completion (separate from HF download handler).

        Does NOT call thread.quit() or thread.wait() — the signal chain
        (worker.finished → thread.quit → thread.finished → deleteLater)
        handles thread cleanup safely. We just update the UI and remove
        our references (the thread/worker objects are kept alive by Qt's
        deleteLater mechanism until they're actually deleted).
        """
        # Remove our references — the objects are still alive via Qt's
        # deleteLater queue and will be cleaned up after thread.finished.
        self._workers.pop(repo_id, None)
        self._threads.pop(repo_id, None)

        comp = self._find_comp_by_repo(repo_id)
        if comp is not None:
            row = self._component_rows.get(comp["key"])
            if row is not None:
                progress = row.property("progress")
                if progress is not None:
                    progress.setVisible(False)
                    progress.setValue(0)
            self._refresh_component_status(comp)

        if success:
            self._log.append(f"✅  {repo_id}: {message}")
            self.log(f"CT2 download complete: {repo_id}")
        else:
            self._log.append(f"❌  {repo_id}: {message}")
            self.log(f"CT2 download failed: {repo_id} — {message}")

    @Slot(str, float)
    def _on_progress(self, repo_id: str, p: float) -> None:
        """Update the matching component row's progress bar + status text."""
        comp = self._find_comp_by_repo(repo_id)
        if comp is None:
            return
        row = self._component_rows.get(comp["key"])
        if row is None:
            return
        progress = row.property("progress")
        if progress is not None:
            progress.setVisible(True)
            progress.setValue(int(p))
        status_badge = row.property("status_badge")
        if status_badge is not None:
            self._set_badge(status_badge, f"{int(p)}%", "badgeWarn")

    @Slot(str, bool, str)
    def _on_finished(self, repo_id: str, success: bool, message: str) -> None:
        thread = self._threads.pop(repo_id, None)
        self._workers.pop(repo_id, None)
        if thread is not None:
            thread.quit()
            thread.wait(2000)

        comp = self._find_comp_by_repo(repo_id)
        if comp is not None:
            row = self._component_rows.get(comp["key"])
            if row is not None:
                progress = row.property("progress")
                if progress is not None:
                    progress.setVisible(False)
                    progress.setValue(0)
            self._refresh_component_status(comp)

        if success:
            self._log.append(f"✅  {repo_id}: {message}")
            self.log(f"Download complete: {repo_id}")
        else:
            self._log.append(f"❌  {repo_id}: {message}")
            self.log(f"Download failed: {repo_id}")
        self._refresh_cache_size()

    def _find_comp_by_repo(self, repo_id: str) -> Optional[dict]:
        for c in _PIPELINE_COMPONENTS:
            if c.get("repo_id") == repo_id:
                return c
        return None
