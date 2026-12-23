"""
VibeVoice Studio — Pipeline & Models Page

Native PySide6 page that mirrors the pipeline-based speech studio architecture:

    VAD -> ASR -> Speaker -> Transcript Builder -> Export

(The standalone wav2vec2 Alignment stage was removed in the M3 migration —
faster-whisper now provides word timestamps natively. The pipeline overview
card still renders an "Alignment" stage tile for backwards-compat with the
5-stage visual, but the underlying engine is a pass-through no-op.)

Layout
------
1. Page header — "Pipeline & Models" / "Manage ASR models and pipeline engines"
2. Pipeline Overview — horizontal 5-stage flow:
        VAD (Silero) -> ASR (Whisper Turbo) -> Alignment (pass-through)
        -> Speaker (Pyannote) -> Export (multi-format)
   Each stage is a small card with: stage name, engine name, status badge
   (available / requires HF token / etc.)
3. ASR Models section — grid of ASR model cards (since V2.1 there is exactly
   ONE registered model — Whisper Large V3 Turbo):
        name (13px bold) + status badge + description (10px muted)
        + badges row (quantization, size, GPU, Diarization/Hotwords/Translate/Word TS).
        Click -> selects as the active model + opens detail panel below.
4. Detail panel (card) — model name (14px bold) + publisher + license +
        full description + metadata grid (size, quantization, languages count,
        recommended VRAM, CUDA support, CPU support) + feature list (OK/MISSING)
        + action buttons (Load, Unload, Download, Verify, Remove, Open Folder).
5. Load progress — progress bar + stage label.

All long-running operations (load / download / unload / remove / verify) run on
a background QThread so the UI never freezes. The page subscribes to the Model
Manager for state changes and re-renders itself when the active model or its
lifecycle state changes.

Engine scope (post-cleanup, V2.1):
  Only `AsrEngineId.WHISPER` is actively used — the registry (`asr/models.py`)
  registers exactly ONE model (whisper-large-v3-turbo). The other `AsrEngineId`
  enum members (VIBEVOICE, PARAKEET, CANARY, MOONSHINE, OWSM, ZAI_CLOUD,
  ARK_ASR, QWEN3_ASR, FUN_ASR) are DEPRECATED — kept in the enum for
  backwards-compat with code that might still reference them, but no model is
  registered for them and `_ENGINE_FEATURES` no longer has entries for them.
  The `AsrEngineId.MOSS` member was removed entirely in V2.1
  (RemoveMOSS-Complete) — the MOSS engine was deleted because it caused
  sampling crashes and adapter issues.
"""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, QObject, Signal, QTimer, Slot
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QScrollArea, QFrame, QProgressBar, QMessageBox,
)

from .base_page import BasePage
from ...asr.types import AsrAdapterState, AsrEngineId, AsrLoadStage, AsrModelMeta
from ...asr.models import get_all_models, get_model_meta
from ...asr.model_manager import model_manager
from ...downloaders.huggingface_downloader import (
    is_model_cached, get_model_path, get_models_dir, get_hf_token,
)
from ...utils.gpu import get_device


# ---------------------------------------------------------------------------
# Color palette — mirrors the Tailwind tokens used in the web preview.
# ---------------------------------------------------------------------------
_EMERALD = "#10b981"
_SKY = "#60a5fa"
_AMBER = "#fbbf24"
_ROSE = "#f43f5e"
_MUTED = "#8b949e"


# ---------------------------------------------------------------------------
# Feature matrix — derived from the engine id. The registry itself doesn't
# carry per-feature flags (keeping it small), so we centralise that knowledge
# here. Adding a new engine = one entry below.
#
# Since V2.3 (CrisperWhisper integration) there are TWO registered ASR engines:
# WHISPER (faster-whisper) and CRISPER_WHISPER. Other AsrEngineId members
# (VIBEVOICE, PARAKEET, CANARY, MOONSHINE, OWSM, ZAI_CLOUD, ARK_ASR,
# QWEN3_ASR, FUN_ASR) are DEPRECATED and intentionally omitted here —
# `_features_for()` falls back to all-False for unknown engines.
# ---------------------------------------------------------------------------
_ENGINE_FEATURES: dict[AsrEngineId, dict[str, bool]] = {
    AsrEngineId.WHISPER: {
        "diarization": False, "hotwords": False, "translate": True,
        "word_timestamps": True,
    },
    AsrEngineId.CRISPER_WHISPER: {
        "diarization": False, "hotwords": False, "translate": False,
        "word_timestamps": True,  # supervised cross-attention, ~30ms error
    },
}


def _features_for(meta: AsrModelMeta) -> dict[str, bool]:
    """Per-engine capability map for a model.

    Prefers the explicit flags on `AsrModelMeta` (set in `models.py`); falls
    back to the static `_ENGINE_FEATURES` map for engines that haven't been
    fully populated in the registry yet.
    """
    base = _ENGINE_FEATURES.get(
        meta.engine, {"diarization": False, "hotwords": False,
                      "translate": False, "word_timestamps": False},
    )
    return {
        "diarization": bool(
            meta.supports_diarization or base.get("diarization", False)
        ),
        "hotwords": bool(
            meta.supports_hotwords or base.get("hotwords", False)
        ),
        "translate": bool(
            meta.supports_translate or base.get("translate", False)
        ),
        "word_timestamps": bool(
            meta.supports_word_timestamps or base.get("word_timestamps", False)
        ),
    }


def _publisher_for(meta: AsrModelMeta) -> str:
    """Publisher = the HuggingFace namespace (the part before '/').

    The legacy `AsrEngineId.ZAI_CLOUD` special case ("Z.ai" publisher) was
    removed — no cloud models are registered anymore.
    """
    repo = meta.hf_repo_id or ""
    if "/" in repo:
        return repo.split("/", 1)[0]
    return "Unknown"


def _license_for(meta: AsrModelMeta) -> str:
    """Best-effort license guess from the engine / repo.

    Since V2.1 only `openai/whisper` (MIT) is registered. The legacy branches
    for OWSM / MOONSHINE / ZAI_CLOUD / QWEN3_ASR / ARK_ASR / FUN_ASR /
    VIBEVOICE / MOSS were removed since no model is registered for those
    engines anymore. Unknown engines fall through to "See repository".
    """
    repo = (meta.hf_repo_id or "").lower()
    if "openai/whisper" in repo:
        return "MIT"
    return "See repository"


def _vram_estimate_gb(meta: AsrModelMeta) -> Optional[float]:
    """Rough VRAM estimate based on size_bytes. Cloud models return None."""
    if meta.size_bytes <= 0:
        return None
    # FP16 weights + activation overhead = 1.4x model size.
    return round(meta.size_bytes / (1024 ** 3) * 1.4, 2)


def _supports_cpu(meta: AsrModelMeta) -> bool:
    """Whether the model can run on CPU. Cloud + bitsandbytes models cannot."""
    if meta.engine == AsrEngineId.ZAI_CLOUD:
        return False
    if "bitsandbytes" in meta.quantization.lower() or "nf4" in meta.quantization.lower():
        return False
    return True


def _supports_cuda(meta: AsrModelMeta) -> bool:
    """Whether the model can run on CUDA. Cloud models don't need CUDA."""
    if meta.engine == AsrEngineId.ZAI_CLOUD:
        return False
    return True


def _has_gpu() -> bool:
    """True if a CUDA-capable GPU is available right now."""
    try:
        return get_device() == "cuda"
    except Exception:
        return False


def _format_size(size_bytes: int) -> str:
    """Human-readable byte size."""
    if size_bytes <= 0:
        return "—"
    gb = size_bytes / (1024 ** 3)
    if gb >= 1:
        return f"{gb:.1f} GB"
    mb = size_bytes / (1024 ** 2)
    return f"{mb:.0f} MB"


def _status_for(meta: AsrModelMeta) -> Tuple[str, str, str]:
    """Return (badge_text, badge_color, badge_obj_name) for a model card.

    Looks at: availability -> engine (cloud) -> cache state -> active model
    lifecycle state.
    """
    if not meta.available:
        return ("Unavailable", _ROSE, "badgeError")

    if meta.engine == AsrEngineId.ZAI_CLOUD:
        return ("Cloud", _SKY, "badgeMuted")

    cached = bool(meta.hf_repo_id) and is_model_cached(meta.hf_repo_id)
    is_active = model_manager.active_model.id == meta.id
    if is_active:
        # Try to get the adapter state. Some engines (e.g. CrisperWhisper) use
        # the new pipeline engine system (AsrEngineRegistry) instead of the old
        # adapter system — get_adapter() raises ValueError for them. In that
        # case, fall back to the cache check below.
        try:
            state = model_manager.active_state
            if state == AsrAdapterState.READY:
                return ("Ready", _EMERALD, "badge")
            if state == AsrAdapterState.LOADING:
                return ("Loading", _AMBER, "badgeWarn")
            if state == AsrAdapterState.DOWNLOADING:
                return ("Downloading", _AMBER, "badgeWarn")
            if state == AsrAdapterState.ERROR:
                return ("Error", _ROSE, "badgeError")
        except (ValueError, Exception):
            # Engine not in the old adapter system (e.g. CrisperWhisper uses
            # the new AsrEngineRegistry). Fall through to the cache check.
            pass
        # UNLOADED — still cached but not loaded.
        if cached:
            return ("Downloaded", _EMERALD, "badge")
        return ("Not downloaded", _MUTED, "badgeMuted")

    if cached:
        return ("Downloaded", _EMERALD, "badge")
    return ("Not downloaded", _MUTED, "badgeMuted")


def _status_icon_for(meta: AsrModelMeta) -> Tuple[str, str, str]:
    """Return (emoji_icon, icon_bg_color, icon_fg_color) for a model card."""
    if not meta.available:
        return ("❌", "rgba(244,63,94,0.10)", _ROSE)
    if meta.engine == AsrEngineId.ZAI_CLOUD:
        return ("☁️", "rgba(96,165,250,0.10)", _SKY)
    cached = bool(meta.hf_repo_id) and is_model_cached(meta.hf_repo_id)
    if cached:
        return ("✅", "rgba(16,185,129,0.10)", _EMERALD)
    return ("⬇️", "rgba(139,148,158,0.10)", _MUTED)


# ===========================================================================
# Background worker — runs Model Manager ops on a QThread with its own
# asyncio event loop.
# ===========================================================================
class _ModelWorker(QObject):
    """Runs an async model-manager operation in a background thread.

    Signals:
      progress(stage_index, total, label, pct) — load progress.
      finished_ok()                             — operation completed.
      failed(message)                           — operation raised.
      log(message)                              — informational log line.
    """

    progress = Signal(int, int, str, float)
    finished_ok = Signal()
    failed = Signal(str)
    log = Signal(str)

    def __init__(
        self,
        op: str,
        model_id: str,
        token: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._op = op  # "load" | "download" | "unload" | "remove" | "verify"
        self._model_id = model_id
        self._token = token

    def run(self) -> None:
        # Use a manual event loop instead of asyncio.run() — asyncio.run()
        # can cause "'tuple' object does not support item assignment" errors
        # when called from a QThread on Windows (ProactorEventLoop policy issue).
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(self._run_async())
            except Exception as exc:
                import traceback
                full_msg = f"{exc}\n\nFull traceback:\n{traceback.format_exc()}"
                print(f"[ModelWorker] FAILED: {exc}", flush=True)
                traceback.print_exc()
                self.failed.emit(full_msg)
                return
        finally:
            try:
                loop.close()
            except Exception:
                pass
        self.finished_ok.emit()

    async def _run_async(self) -> None:
        meta = get_model_meta(self._model_id)
        if meta is None:
            self.failed.emit(f"Unknown model: {self._model_id}")
            return

        if self._op == "load":
            await self._do_load(meta)
        elif self._op == "download":
            await self._do_download(meta)
        elif self._op == "unload":
            await self._do_unload(meta)
        elif self._op == "remove":
            await self._do_remove(meta)
        elif self._op == "verify":
            await self._do_verify(meta)
        else:
            self.failed.emit(f"Unknown op: {self._op}")
            return

        self.finished_ok.emit()

    # ----- operations ------------------------------------------------------
    async def _do_load(self, meta: AsrModelMeta) -> None:
        if model_manager.active_model.id != meta.id:
            self.log.emit(f"Switching active model -> {meta.name} ...")
            await model_manager.select_model(meta.id)

        def _on_progress(stage: AsrLoadStage) -> None:
            self.progress.emit(stage.index, stage.total, stage.label, stage.progress)

        self.log.emit(f"Loading {meta.name} ...")
        await model_manager.load_active(on_progress=_on_progress)
        self.log.emit(f"{meta.name} is ready.")

    async def _do_download(self, meta: AsrModelMeta) -> None:
        if meta.engine == AsrEngineId.ZAI_CLOUD:
            self.log.emit("Cloud model — nothing to download.")
            return
        from ...downloaders.huggingface_downloader import download_model

        def _on_progress(pct: float) -> None:
            self.progress.emit(0, 1, "Downloading", pct)

        self.log.emit(f"Downloading {meta.hf_repo_id} ...")
        await download_model(
            repo_id=meta.hf_repo_id, on_progress=_on_progress, token=self._token,
        )
        self.log.emit(f"Download complete for {meta.name}.")

    async def _do_unload(self, meta: AsrModelMeta) -> None:
        if model_manager.active_model.id != meta.id:
            self.log.emit("Model is not active — nothing to unload.")
            return
        self.log.emit(f"Unloading {meta.name} ...")
        await model_manager.unload_active()
        self.log.emit(f"{meta.name} unloaded.")

    async def _do_remove(self, meta: AsrModelMeta) -> None:
        if meta.engine == AsrEngineId.ZAI_CLOUD:
            self.failed.emit("Cloud model has no local cache to remove.")
            return
        if model_manager.active_model.id == meta.id and \
                model_manager.is_ready:
            self.log.emit(f"Unloading {meta.name} before removing cache ...")
            await model_manager.unload_active()
        p = get_model_path(meta.hf_repo_id)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            self.log.emit(f"Removed cached files at {p}.")
        else:
            self.log.emit("No cached files found.")

    async def _do_verify(self, meta: AsrModelMeta) -> None:
        if meta.engine == AsrEngineId.ZAI_CLOUD:
            self.log.emit("Cloud model — verification N/A.")
            return
        cached = is_model_cached(meta.hf_repo_id)
        if cached:
            p = get_model_path(meta.hf_repo_id)
            files = list(p.iterdir()) if p.exists() else []
            self.log.emit(
                f"OK — {meta.name} cache verified ({len(files)} files at {p})."
            )
        else:
            self.log.emit(f"MISSING — {meta.name} is not cached locally.")


# ===========================================================================
# Layout utilities
# ===========================================================================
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
# Pipeline stages metadata (static — describes the 5-stage pipeline)
# ===========================================================================
_PIPELINE_STAGES: List[dict] = [
    {
        "key": "vad",
        "icon": "🎯",
        "name": "VAD",
        "engine": "Silero VAD",
        "hint": "Auto-loaded from torch.hub",
        "size": "~10 MB",
        "status_key": "available",
    },
    {
        "key": "asr",
        "icon": "🎙️",
        "name": "ASR",
        "engine": "Whisper Turbo",
        "hint": "Selectable — see cards below",
        "size": "1.5 GB",
        "status_key": "asr",
    },
    {
        "key": "alignment",
        "icon": "⏱️",
        "name": "Alignment",
        "engine": "Pass-through",
        "hint": "Removed in M3 — faster-whisper provides word timestamps",
        "size": "Built-in",
        "status_key": "available",
    },
    {
        "key": "speaker",
        "icon": "👥",
        "name": "Speaker",
        "engine": "Pyannote 3.1",
        "hint": "Requires HuggingFace token",
        "size": "~30 MB",
        "status_key": "pyannote",
    },
    {
        "key": "export",
        "icon": "📦",
        "name": "Export",
        "engine": "Multi-format",
        "hint": "TXT/SRT/JSON/VTT/CSV/MD/DOCX",
        "size": "Built-in",
        "status_key": "available",
    },
]


# ===========================================================================
# ModelsPage
# ===========================================================================
class ModelsPage(BasePage):
    """Pipeline & Models page — pipeline overview + 2 ASR model cards + detail."""

    def __init__(
        self,
        ctx,
        title: str = "Pipeline & Models",
        subtitle: str = "Manage ASR models and pipeline engines",
    ) -> None:
        super().__init__(ctx, title, subtitle)

        self._worker: Optional[_ModelWorker] = None
        self._worker_thread: Optional[QThread] = None
        self._current_meta: Optional[AsrModelMeta] = None
        self._unsub_mm: Optional[Callable[[], None]] = None
        self._model_cards: dict[str, QFrame] = {}
        self._pipeline_cards: dict[str, QFrame] = {}
        self._pipeline_badges: dict[str, QLabel] = {}

        self._build_ui()
        self._populate_grid()
        self._refresh_pipeline_status()
        self._subscribe_mm()

        # Auto-select the active model if any.
        try:
            active = model_manager.active_model
        except Exception:
            active = None
        if active is not None:
            self._select_model(active.id)

    # ===================================================================
    # UI construction
    # ===================================================================
    def _build_ui(self) -> None:
        """Build the page: scroll -> pipeline -> grid -> detail -> progress."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        container = QWidget()
        self._container_layout = QVBoxLayout(container)
        self._container_layout.setContentsMargins(0, 0, 0, 0)
        self._container_layout.setSpacing(16)

        # --- Pipeline Overview section (NEW) ------------------------------
        self._build_pipeline_overview()
        # --- ASR Models section (grid) ------------------------------------
        self._build_models_section()
        # --- Detail panel (initially hidden) ------------------------------
        self._build_detail_panel()
        # --- Load progress (initially hidden) -----------------------------
        self._build_progress_panel()

        self._container_layout.addStretch()
        scroll.setWidget(container)
        self.content_layout.addWidget(scroll)

    # -------------------------------------------------------------------
    # Pipeline Overview section
    # -------------------------------------------------------------------
    def _build_pipeline_overview(self) -> None:
        """Horizontal 5-stage flow: VAD -> ASR -> Alignment -> Speaker -> Export."""
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🔗", "Pipeline Overview"))

        card = QFrame()
        card.setObjectName("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        flow = QHBoxLayout()
        flow.setSpacing(6)
        flow.setContentsMargins(0, 0, 0, 0)

        n_stages = len(_PIPELINE_STAGES)
        for i, stage in enumerate(_PIPELINE_STAGES):
            stage_card, badge = self._make_pipeline_stage_card(stage)
            flow.addWidget(stage_card, 1)
            self._pipeline_cards[stage["key"]] = stage_card
            self._pipeline_badges[stage["key"]] = badge
            # Arrow between stages (not after the last one).
            if i < n_stages - 1:
                arrow = QLabel("→")
                arrow.setStyleSheet(
                    f"color: {_MUTED}; font-size: 18px; font-weight: 300;"
                    "background: transparent;"
                )
                arrow.setAlignment(Qt.AlignCenter)
                arrow.setFixedWidth(20)
                flow.addWidget(arrow, 0, Qt.AlignVCenter)

        outer.addLayout(flow)

        # Cache directory hint (right side, muted).
        try:
            cache_dir = str(get_models_dir())
        except Exception:
            cache_dir = "—"
        if len(cache_dir) > 80:
            cache_dir = "..." + cache_dir[-79:]
        hint = QLabel(f"💾  Cache:  {cache_dir}")
        hint.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        hint.setWordWrap(True)
        outer.addWidget(hint)

        section.addWidget(card)
        self._container_layout.addLayout(section)

    def _make_pipeline_stage_card(self, stage: dict) -> Tuple[QFrame, QLabel]:
        """Build one pipeline stage card.

        Layout: [icon (32x32)] [stage name + engine name] [status badge]
        """
        card = QFrame()
        card.setObjectName("card")
        card.setStyleSheet(
            "QFrame#card { background-color: #161b22;"
            "  border: 1px solid #21262d; border-radius: 10px; }"
        )
        card.setMinimumHeight(96)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        # --- Top: icon + stage name ---
        top = QHBoxLayout()
        top.setSpacing(8)
        top.setContentsMargins(0, 0, 0, 0)

        icon_lbl = QLabel(stage["icon"])
        icon_lbl.setFixedSize(28, 28)
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setStyleSheet(
            "background-color: rgba(16,185,129,0.10); color: #10b981;"
            "  border-radius: 8px; font-size: 13px;"
        )
        top.addWidget(icon_lbl, 0, Qt.AlignVCenter)

        name_col = QVBoxLayout()
        name_col.setSpacing(1)
        name_col.setContentsMargins(0, 0, 0, 0)

        name_lbl = QLabel(stage["name"])
        name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 11px; font-weight: 700; background: transparent;"
        )
        name_col.addWidget(name_lbl)

        engine_lbl = QLabel(stage["engine"])
        engine_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        engine_lbl.setWordWrap(True)
        name_col.addWidget(engine_lbl)
        top.addLayout(name_col, 1)
        layout.addLayout(top)

        # --- Hint ---
        hint_lbl = QLabel(stage["hint"])
        hint_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; background: transparent;"
        )
        hint_lbl.setWordWrap(True)
        layout.addWidget(hint_lbl)

        # --- Status badge (updated dynamically) ---
        badge = self._make_badge("...", "badgeMuted")
        layout.addWidget(badge, 0, Qt.AlignLeft)

        return card, badge

    def _refresh_pipeline_status(self) -> None:
        """Update each pipeline stage's status badge based on current state."""
        # --- ASR stage: shows the active model's state ---
        asr_badge = self._pipeline_badges.get("asr")
        if asr_badge is not None:
            try:
                active = model_manager.active_model
            except Exception:
                active = None
            if active is not None:
                try:
                    state = model_manager.active_state
                    if state == AsrAdapterState.READY:
                        self._set_badge(asr_badge, "Ready", "badge")
                    elif state == AsrAdapterState.LOADING:
                        self._set_badge(asr_badge, "Loading", "badgeWarn")
                    elif state == AsrAdapterState.DOWNLOADING:
                        self._set_badge(asr_badge, "Downloading", "badgeWarn")
                    elif state == AsrAdapterState.ERROR:
                        self._set_badge(asr_badge, "Error", "badgeError")
                    else:
                        cached = bool(active.hf_repo_id) and is_model_cached(active.hf_repo_id)
                        if cached:
                            self._set_badge(asr_badge, "Downloaded", "badge")
                        else:
                            self._set_badge(asr_badge, "Not downloaded", "badgeMuted")
                except (ValueError, Exception):
                    # Engine not in the old adapter system (e.g. CrisperWhisper)
                    cached = bool(active.hf_repo_id) and is_model_cached(active.hf_repo_id)
                    if cached:
                        self._set_badge(asr_badge, "Downloaded", "badge")
                    else:
                        self._set_badge(asr_badge, "Not downloaded", "badgeMuted")
            else:
                self._set_badge(asr_badge, "Select model", "badgeMuted")

        # --- Speaker stage: needs HF token ---
        speaker_badge = self._pipeline_badges.get("speaker")
        if speaker_badge is not None:
            token = get_hf_token()
            if token:
                self._set_badge(speaker_badge, "Token set", "badge")
            else:
                self._set_badge(speaker_badge, "Needs HF token", "badgeWarn")

        # --- VAD / Alignment / Export: always available ---
        for key in ("vad", "alignment", "export"):
            badge = self._pipeline_badges.get(key)
            if badge is not None:
                self._set_badge(badge, "Available", "badge")

    def _set_badge(self, badge: QLabel, text: str, obj_name: str) -> None:
        """Update a badge label's text + objectName (re-polishes the QSS)."""
        badge.setText(text)
        badge.setObjectName(obj_name)
        badge.style().unpolish(badge)
        badge.style().polish(badge)

    # -------------------------------------------------------------------
    # ASR Models section (2-column grid)
    # -------------------------------------------------------------------
    def _build_models_section(self) -> None:
        """Section title + 2-column model card grid."""
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        section.addWidget(self.make_section_title("🎙️", "ASR Models"))

        # Host frame holds the grid; needed so we can clear + rebuild.
        self._grid_host = QWidget()
        self._grid_layout = QGridLayout(self._grid_host)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setHorizontalSpacing(12)
        self._grid_layout.setVerticalSpacing(12)
        section.addWidget(self._grid_host)
        self._container_layout.addLayout(section)

    def _populate_grid(self) -> None:
        """(Re)build the 2-column model card grid."""
        _clear_layout(self._grid_layout)
        self._model_cards = {}

        try:
            active_id = model_manager.active_model.id
        except Exception:
            active_id = ""

        models = get_all_models()
        if not models:
            empty = QLabel("No ASR models registered.")
            empty.setStyleSheet(
                f"color: {_MUTED}; font-size: 10px; padding: 24px;"
                "background: transparent;"
            )
            empty.setAlignment(Qt.AlignCenter)
            self._grid_layout.addWidget(empty, 0, 0, 1, 2)
            return

        for i, meta in enumerate(models):
            row, col = divmod(i, 2)
            card = self._make_model_card(meta, is_active=(meta.id == active_id))
            self._grid_layout.addWidget(card, row, col)
            self._model_cards[meta.id] = card

        # Make both columns stretch equally.
        self._grid_layout.setColumnStretch(0, 1)
        self._grid_layout.setColumnStretch(1, 1)

    def _make_model_card(self, meta: AsrModelMeta, is_active: bool = False) -> QFrame:
        """Build one ASR model card for the grid.

        Layout: [top: status icon + name + status badge]
                [middle: description (10px muted, word-wrapped)]
                [bottom: badges row — quant / size / GPU / feature badges]
        Hover:  border -> emerald (via QFrame#cardHover).
        Click:  selects the model + opens the detail panel.
        """
        card = QFrame()
        card.setObjectName("cardHover" if not is_active else "cardActive")
        # Hover effect: emerald border on mouse-over (active cards keep emerald).
        if is_active:
            card.setStyleSheet(
                "QFrame#cardActive { background-color: #161b22;"
                "  border: 1px solid #10b981; border-radius: 12px; }"
            )
        else:
            card.setStyleSheet(
                "QFrame#cardHover { background-color: #161b22;"
                "  border: 1px solid #21262d; border-radius: 12px; }"
                "QFrame#cardHover:hover { border-color: #10b981;"
                "  background-color: #1a2e26; }"
            )
        card.setCursor(Qt.PointingHandCursor)
        card.setMinimumHeight(160)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        # --- Top row: status icon + name + status badge -----------------
        top = QHBoxLayout()
        top.setSpacing(10)
        top.setContentsMargins(0, 0, 0, 0)

        icon_emoji, icon_bg, icon_fg = _status_icon_for(meta)
        icon_lbl = QLabel(icon_emoji)
        icon_lbl.setFixedSize(32, 32)
        icon_lbl.setAlignment(Qt.AlignCenter)
        icon_lbl.setStyleSheet(
            f"background-color: {icon_bg}; color: {icon_fg};"
            "  border-radius: 8px; font-size: 13px;"
        )
        top.addWidget(icon_lbl, 0, Qt.AlignVCenter)

        name_lbl = QLabel(meta.name)
        name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 12px; font-weight: 700; background: transparent;"
        )
        name_lbl.setWordWrap(True)
        top.addWidget(name_lbl, 1, Qt.AlignVCenter)

        badge_text, _, badge_obj = _status_for(meta)
        badge = self._make_badge(badge_text, badge_obj)
        top.addWidget(badge, 0, Qt.AlignVCenter)
        layout.addLayout(top)

        # --- Description (10px muted, word-wrapped) ---------------------
        desc = QLabel(meta.description)
        desc.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        desc.setWordWrap(True)
        # Limit to ~3 lines so cards in the same row stay aligned.
        desc.setMaximumHeight(48)
        desc.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(desc, 1)

        # --- Badges row: quantization / size / GPU / feature badges ------
        badges = QHBoxLayout()
        badges.setSpacing(6)
        badges.setContentsMargins(0, 0, 0, 0)

        # Quantization badge (e.g. FP16, INT8, NF4, cloud)
        quant_lbl = meta.quantization
        badges.addWidget(self._make_badge(quant_lbl, "badgeMuted"))

        # Size badge
        if meta.size_bytes > 0:
            badges.addWidget(self._make_badge(_format_size(meta.size_bytes), "badgeMuted"))
        elif meta.engine == AsrEngineId.ZAI_CLOUD:
            badges.addWidget(self._make_badge("Cloud", "badgeMuted"))

        # GPU badge — emerald if CUDA-supported, muted otherwise
        if _supports_cuda(meta):
            badges.addWidget(self._make_badge("GPU", "badge"))
        else:
            badges.addWidget(self._make_badge("CPU only", "badgeMuted"))

        # Feature badges — only show supported features
        feats = _features_for(meta)
        feature_map: List[Tuple[str, bool]] = [
            ("Diarization", feats["diarization"]),
            ("Hotwords",    feats["hotwords"]),
            ("Translate",   feats["translate"]),
            ("Word TS",     feats["word_timestamps"]),
        ]
        for feat_name, supported in feature_map:
            if supported:
                badges.addWidget(self._make_badge(feat_name, "badgeMuted"))

        badges.addStretch()
        layout.addLayout(badges)

        # Click -> select this model + open detail panel.
        card.mousePressEvent = lambda e, m=meta: self._on_card_clicked(m)
        return card

    # -------------------------------------------------------------------
    # Badge helper
    # -------------------------------------------------------------------
    def _make_badge(self, text: str, badge_type: str = "badgeMuted") -> QLabel:
        """Small pill-shaped badge.

        `badge_type` may be the objectName directly (`badge`, `badgeWarn`,
        `badgeError`, `badgeMuted`) or one of the friendly aliases
        (`ready`, `warn`, `error`, `muted`).
        """
        aliases = {
            "ready": "badge",
            "warn":  "badgeWarn",
            "error": "badgeError",
            "muted": "badgeMuted",
        }
        obj_name = aliases.get(badge_type, badge_type)
        badge = QLabel(text)
        badge.setObjectName(obj_name)
        badge.setAlignment(Qt.AlignCenter)
        # Force QSS to re-evaluate (in case it was a runtime type change).
        badge.style().unpolish(badge)
        badge.style().polish(badge)
        return badge

    # -------------------------------------------------------------------
    # Detail panel (card below the grid)
    # -------------------------------------------------------------------
    def _build_detail_panel(self) -> None:
        """Empty card shown when no model is selected.

        When a model is selected, `_refresh_detail()` fills in the title,
        description, metadata grid, feature list, and action buttons.
        """
        section = QVBoxLayout()
        section.setSpacing(10)
        section.setContentsMargins(0, 0, 0, 0)
        self._detail_section_title = self.make_section_title("🔍", "Model Details")
        section.addWidget(self._detail_section_title)

        self._detail_card = QFrame()
        self._detail_card.setObjectName("card")
        outer = QVBoxLayout(self._detail_card)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(14)

        # --- Header row: name + publisher + license + status badge ------
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        header_row.setContentsMargins(0, 0, 0, 0)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.setContentsMargins(0, 0, 0, 0)
        self._detail_name_lbl = QLabel("Select a model from the grid above")
        self._detail_name_lbl.setStyleSheet(
            "color: #e5e7eb; font-size: 14px; font-weight: 700; background: transparent;"
        )
        self._detail_name_lbl.setWordWrap(True)
        self._detail_pub_lbl = QLabel("")
        self._detail_pub_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        title_col.addWidget(self._detail_name_lbl)
        title_col.addWidget(self._detail_pub_lbl)
        header_row.addLayout(title_col, 1)

        self._detail_badge = self._make_badge("—", "badgeMuted")
        header_row.addWidget(self._detail_badge, 0, Qt.AlignTop)
        outer.addLayout(header_row)

        # --- Description (full) ------------------------------------------
        self._detail_desc_lbl = QLabel("")
        self._detail_desc_lbl.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        self._detail_desc_lbl.setWordWrap(True)
        outer.addWidget(self._detail_desc_lbl)

        # --- Metadata grid (2 rows x 3 cols) -----------------------------
        meta_title = QLabel("METADATA")
        meta_title.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent; margin-top: 4px;"
        )
        outer.addWidget(meta_title)

        self._meta_grid_host = QWidget()
        self._meta_grid = QGridLayout(self._meta_grid_host)
        self._meta_grid.setContentsMargins(0, 0, 0, 0)
        self._meta_grid.setHorizontalSpacing(16)
        self._meta_grid.setVerticalSpacing(8)
        self._meta_labels: dict[str, QLabel] = {}
        for row, key in enumerate([
            ("Size", "size"),
            ("Quantization", "quant"),
            ("Languages", "langs"),
            ("Recommended VRAM", "vram"),
            ("CUDA Support", "cuda"),
            ("CPU Support", "cpu"),
        ]):
            label_text, key_id = key
            cell = QVBoxLayout()
            cell.setSpacing(2)
            cell.setContentsMargins(0, 0, 0, 0)
            k = QLabel(label_text.upper())
            k.setStyleSheet(
                f"color: {_MUTED}; font-size: 7px; font-weight: 600;"
                "letter-spacing: 0.5px; background: transparent;"
            )
            v = QLabel("—")
            v.setStyleSheet(
                "color: #e5e7eb; font-size: 11px; font-weight: 600; background: transparent;"
            )
            v.setWordWrap(True)
            cell.addWidget(k)
            cell.addWidget(v)
            host = QWidget()
            host.setLayout(cell)
            self._meta_grid.addWidget(host, row // 3, row % 3)
            self._meta_labels[key_id] = v
        for c in range(3):
            self._meta_grid.setColumnStretch(c, 1)
        outer.addWidget(self._meta_grid_host)

        # --- Feature list with OK / MISSING icons ------------------------
        feat_title = QLabel("FEATURES")
        feat_title.setStyleSheet(
            f"color: {_MUTED}; font-size: 9px; font-weight: 600;"
            "letter-spacing: 0.5px; background: transparent; margin-top: 4px;"
        )
        outer.addWidget(feat_title)

        self._feat_grid_host = QWidget()
        self._feat_grid = QGridLayout(self._feat_grid_host)
        self._feat_grid.setContentsMargins(0, 0, 0, 0)
        self._feat_grid.setHorizontalSpacing(16)
        self._feat_grid.setVerticalSpacing(6)
        self._feat_labels: dict[str, QLabel] = {}
        for col, key in enumerate(
            ["Diarization", "Hotwords", "Translate", "Word Timestamps"]
        ):
            cell = QHBoxLayout()
            cell.setSpacing(6)
            cell.setContentsMargins(0, 0, 0, 0)
            icon = QLabel("❌")
            icon.setStyleSheet("background: transparent; font-size: 11px;")
            name = QLabel(key)
            name.setStyleSheet(
                "color: #e5e7eb; font-size: 10px; background: transparent;"
            )
            cell.addWidget(icon)
            cell.addWidget(name, 1)
            host = QWidget()
            host.setLayout(cell)
            self._feat_grid.addWidget(host, 0, col)
            self._feat_labels[key] = icon
        for c in range(4):
            self._feat_grid.setColumnStretch(c, 1)
        outer.addWidget(self._feat_grid_host)

        # --- Action buttons row ------------------------------------------
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.setContentsMargins(0, 4, 0, 0)

        self._btn_load = QPushButton("Load Model")
        self._btn_load.setObjectName("start_btn")
        self._btn_load.setCursor(Qt.PointingHandCursor)
        self._btn_load.clicked.connect(lambda: self._start_op("load"))

        self._btn_unload = QPushButton("Unload")
        self._btn_unload.setCursor(Qt.PointingHandCursor)
        self._btn_unload.clicked.connect(lambda: self._start_op("unload"))

        self._btn_download = QPushButton("Download")
        self._btn_download.setCursor(Qt.PointingHandCursor)
        self._btn_download.clicked.connect(lambda: self._start_op("download"))

        self._btn_verify = QPushButton("Verify")
        self._btn_verify.setCursor(Qt.PointingHandCursor)
        self._btn_verify.clicked.connect(lambda: self._start_op("verify"))

        self._btn_remove = QPushButton("Remove")
        self._btn_remove.setCursor(Qt.PointingHandCursor)
        self._btn_remove.setStyleSheet(
            "QPushButton { background-color: #7f1d1d; color: #fecaca;"
            "  border: 1px solid #991b1b; border-radius: 8px; padding: 8px 14px;"
            "  font-weight: 500; font-size: 10px; }"
            "QPushButton:hover { background-color: #991b1b; }"
            "QPushButton:disabled { background-color: #2a1515; color: #484848;"
            "  border-color: #2a1515; }"
        )
        self._btn_remove.clicked.connect(self._confirm_remove)

        self._btn_open_folder = QPushButton("Open Folder")
        self._btn_open_folder.setCursor(Qt.PointingHandCursor)
        self._btn_open_folder.clicked.connect(self._open_folder)

        for b in (self._btn_load, self._btn_unload, self._btn_download,
                  self._btn_verify, self._btn_remove, self._btn_open_folder):
            btn_row.addWidget(b)
        btn_row.addStretch()
        outer.addLayout(btn_row)

        section.addWidget(self._detail_card)
        self._container_layout.addLayout(section)

    # -------------------------------------------------------------------
    # Load progress panel
    # -------------------------------------------------------------------
    def _build_progress_panel(self) -> None:
        """Progress bar + stage label, shown while an op is running."""
        self._progress_panel = QFrame()
        self._progress_panel.setObjectName("card")
        outer = QVBoxLayout(self._progress_panel)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(6)

        self._progress_label = QLabel("")
        self._progress_label.setStyleSheet(
            f"color: #e5e7eb; font-size: 10px; font-weight: 600; background: transparent;"
        )
        outer.addWidget(self._progress_label)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        self._progress.setStyleSheet(
            "QProgressBar { background-color: #21262d; border: none;"
            "  border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #10b981; border-radius: 3px; }"
        )
        outer.addWidget(self._progress)

        self._progress_sub = QLabel("")
        self._progress_sub.setStyleSheet(
            f"color: {_MUTED}; font-size: 10px; background: transparent;"
        )
        outer.addWidget(self._progress_sub)

        self._progress_panel.setVisible(False)
        self._container_layout.addWidget(self._progress_panel)

    # ===================================================================
    # Selection + detail rendering
    # ===================================================================
    def _on_card_clicked(self, meta: AsrModelMeta) -> None:
        """Mouse-click handler on a model card."""
        self._select_model(meta.id)

    def _select_model(self, model_id: str) -> None:
        """Select a model + refresh the detail panel."""
        meta = get_model_meta(model_id)
        if meta is None:
            return
        self._current_meta = meta

        # Update active-card styling — the previously selected card returns
        # to the hover style; the new one becomes emerald-bordered.
        try:
            active_id = model_manager.active_model.id
        except Exception:
            active_id = ""
        for mid, card in self._model_cards.items():
            if mid == meta.id or mid == active_id:
                card.setObjectName("cardActive")
                card.setStyleSheet(
                    "QFrame#cardActive { background-color: #161b22;"
                    "  border: 1px solid #10b981; border-radius: 12px; }"
                )
            else:
                card.setObjectName("cardHover")
                card.setStyleSheet(
                    "QFrame#cardHover { background-color: #161b22;"
                    "  border: 1px solid #21262d; border-radius: 12px; }"
                    "QFrame#cardHover:hover { border-color: #10b981;"
                    "  background-color: #1a2e26; }"
                )
        self._refresh_detail()

    def _refresh_detail(self) -> None:
        """Re-render the detail panel for the currently-selected model."""
        meta = self._current_meta
        if meta is None:
            self._detail_name_lbl.setText("Select a model from the grid above")
            self._detail_pub_lbl.setText("")
            self._detail_desc_lbl.setText("")
            self._set_actions_enabled(False)
            return

        self._detail_name_lbl.setText(meta.name)
        publisher = _publisher_for(meta)
        license_ = _license_for(meta)
        self._detail_pub_lbl.setText(f"{publisher}  ·  {license_}")
        self._detail_desc_lbl.setText(meta.description)

        # Status badge
        badge_text, _, badge_obj = _status_for(meta)
        self._detail_badge.setText(badge_text)
        self._detail_badge.setObjectName(badge_obj)
        self._detail_badge.style().unpolish(self._detail_badge)
        self._detail_badge.style().polish(self._detail_badge)

        # Metadata grid.
        self._meta_labels["size"].setText(_format_size(meta.size_bytes))
        self._meta_labels["quant"].setText(meta.quantization)
        langs_count = len(meta.languages) if meta.languages else 0
        self._meta_labels["langs"].setText(
            f"{langs_count} language{'s' if langs_count != 1 else ''}"
        )
        vram = _vram_estimate_gb(meta)
        self._meta_labels["vram"].setText(
            f"{vram:.2f} GB" if vram is not None else "—"
        )

        cuda_ok = _supports_cuda(meta)
        self._meta_labels["cuda"].setText(
            "✅ Supported" if cuda_ok else "❌ Not supported"
        )
        cpu_ok = _supports_cpu(meta)
        self._meta_labels["cpu"].setText(
            "✅ Supported" if cpu_ok else "❌ Not supported"
        )

        # Feature list with OK / MISSING icons.
        feats = _features_for(meta)
        for key, label_key in [
            ("diarization", "Diarization"),
            ("hotwords", "Hotwords"),
            ("translate", "Translate"),
            ("word_timestamps", "Word Timestamps"),
        ]:
            on = feats.get(key, False)
            self._feat_labels[label_key].setText("✅" if on else "❌")
            self._feat_labels[label_key].setStyleSheet(
                f"background: transparent; font-size: 11px; color: {_EMERALD if on else _MUTED};"
            )

        # Action button states.
        is_active = False
        try:
            is_active = model_manager.active_model.id == meta.id
        except Exception:
            is_active = False
        self._set_actions_enabled(True, meta=meta, is_active=is_active)

    # ===================================================================
    # Action button enable/disable logic
    # ===================================================================
    def _set_actions_enabled(
        self,
        enabled: bool,
        meta: Optional[AsrModelMeta] = None,
        is_active: bool = False,
    ) -> None:
        if not enabled or meta is None:
            for b in (self._btn_load, self._btn_unload, self._btn_download,
                      self._btn_verify, self._btn_remove, self._btn_open_folder):
                b.setEnabled(False)
            return

        busy = self._worker is not None
        is_cloud = meta.engine == AsrEngineId.ZAI_CLOUD
        cached = is_cloud or (
            bool(meta.hf_repo_id) and is_model_cached(meta.hf_repo_id)
        )
        # Safely check is_ready — engines not in the old adapter system
        # (e.g. CrisperWhisper) raise ValueError via active_state.
        try:
            ready = is_active and model_manager.is_ready
        except (ValueError, Exception):
            ready = False

        self._btn_load.setEnabled(
            not busy and not is_cloud and cached and not ready
        )
        # Safely check active_state — engines not in the old adapter system
        # (e.g. CrisperWhisper) raise ValueError. In that case, treat as
        # not ready (can't unload via the old system).
        try:
            _active_state = model_manager.active_state if is_active else None
        except (ValueError, Exception):
            _active_state = None
        self._btn_unload.setEnabled(
            not busy and is_active and _active_state is not None and (
                _active_state in (
                    AsrAdapterState.READY, AsrAdapterState.LOADING,
                    AsrAdapterState.DOWNLOADING, AsrAdapterState.ERROR,
                )
            )
        )
        self._btn_download.setEnabled(
            not busy and not is_cloud and not cached
        )
        self._btn_verify.setEnabled(not busy and not is_cloud and cached)
        self._btn_remove.setEnabled(not busy and not is_cloud and cached)
        self._btn_open_folder.setEnabled(not is_cloud and cached)

    # ===================================================================
    # Operations
    # ===================================================================
    def _start_op(self, op: str) -> None:
        """Kick off a background model-manager operation."""
        if self._worker is not None:
            return
        meta = self._current_meta
        if meta is None:
            return

        self._worker = _ModelWorker(op=op, model_id=meta.id, token=get_hf_token())
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)

        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished_ok)
        self._worker.failed.connect(self._on_failed)
        self._worker.log.connect(self._on_log)
        self._worker_thread.started.connect(self._worker.run)

        # Show progress UI.
        self._progress_panel.setVisible(True)
        self._progress.setValue(0)
        labels = {
            "load": ("Loading model", "Loading model weights into memory..."),
            "download": ("Downloading", "Fetching model files from HuggingFace..."),
            "unload": ("Unloading", "Releasing model from memory..."),
            "remove": ("Removing", "Deleting cached model files..."),
            "verify": ("Verifying", "Checking cached files..."),
        }
        title, sub = labels.get(op, (op, ""))
        self._progress_label.setText(title)
        self._progress_sub.setText(sub)
        self._set_actions_enabled(False)

        self._worker_thread.start()

    def _confirm_remove(self) -> None:
        """Confirm-before-remove dialog, then kick off the remove op."""
        meta = self._current_meta
        if meta is None:
            return
        if meta.engine == AsrEngineId.ZAI_CLOUD:
            return
        if not (meta.hf_repo_id and is_model_cached(meta.hf_repo_id)):
            return
        reply = QMessageBox.warning(
            self, "Remove Model",
            f"Remove the cached files for '{meta.name}'?\n\n"
            f"This deletes the local model files. You can re-download them later.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self._start_op("remove")

    def _open_folder(self) -> None:
        """Open the model's cache directory in the OS file explorer."""
        meta = self._current_meta
        if meta is None or meta.engine == AsrEngineId.ZAI_CLOUD:
            return
        if not (meta.hf_repo_id and is_model_cached(meta.hf_repo_id)):
            return
        p = get_model_path(meta.hf_repo_id)
        if not p.exists():
            return
        # Cross-platform "open folder".
        import sys as _sys
        import subprocess as _sp
        try:
            if _sys.platform == "win32":
                _sp.Popen(["explorer", str(p)])
            elif _sys.platform == "darwin":
                _sp.Popen(["open", str(p)])
            else:
                _sp.Popen(["xdg-open", str(p)])
        except Exception as exc:  # noqa: BLE001
            self.log(f"Failed to open folder: {exc}")

    # ===================================================================
    # Worker callbacks
    # ===================================================================
    @Slot(int, int, str, float)
    def _on_progress(self, stage_index: int, total: int, label: str, pct: float) -> None:
        """Worker progress callback — update the progress bar + sub label."""
        self._progress.setMaximum(100)
        self._progress.setValue(int(pct))
        self._progress_sub.setText(
            f"[{stage_index + 1}/{total}] {label} — {pct:.0f}%"
        )

    @Slot()
    def _on_finished_ok(self) -> None:
        """Worker finished successfully — refresh UI."""
        self._cleanup_worker()
        self._populate_grid()
        self._refresh_pipeline_status()
        # Re-highlight the currently-selected card.
        if self._current_meta is not None:
            self._select_model(self._current_meta.id)
        self._refresh_detail()

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        """Worker raised — log + show dialog."""
        self._cleanup_worker()
        self.log(f"Model operation failed: {message[:200]}")
        # Show full error in a resizable dialog
        msg_box = QMessageBox(self)
        msg_box.setIcon(QMessageBox.Critical)
        msg_box.setWindowTitle("Operation Failed")
        # Show just the first line as the main text, full detail as informative text
        first_line = message.split('\n')[0] if message else "Unknown error"
        msg_box.setText(first_line)
        if len(message) > 100:
            msg_box.setInformativeText(message)
        msg_box.exec()
        self._refresh_detail()

    @Slot(str)
    def _on_log(self, message: str) -> None:
        self.log(message)

    def _cleanup_worker(self) -> None:
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait(3000)
            self._worker_thread = None
        self._worker = None
        self._progress_panel.setVisible(False)
        self._progress.setValue(0)

    # ===================================================================
    # Model Manager subscription
    # ===================================================================
    def _subscribe_mm(self) -> None:
        """Subscribe to Model Manager state changes."""
        try:
            self._unsub_mm = model_manager.subscribe(self._on_mm_changed)
        except Exception:
            self._unsub_mm = None

    def _on_mm_changed(self) -> None:
        """Model Manager state changed — refresh on the next tick."""
        QTimer.singleShot(0, self._on_mm_changed_deferred)

    @Slot()
    def _on_mm_changed_deferred(self) -> None:
        """Rebuild the grid + refresh the detail panel."""
        self._populate_grid()
        self._refresh_pipeline_status()
        if self._current_meta is not None:
            self._select_model(self._current_meta.id)
        self._refresh_detail()

    # ===================================================================
    # BasePage overrides
    # ===================================================================
    def refresh(self) -> None:
        """Called when the page becomes active — refresh everything."""
        self._populate_grid()
        self._refresh_pipeline_status()
        if self._current_meta is not None:
            self._select_model(self._current_meta.id)
        self._refresh_detail()
