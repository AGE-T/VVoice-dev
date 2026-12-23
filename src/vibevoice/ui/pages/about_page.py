"""
VibeVoice Studio - About Page

App identity, version, pipeline architecture, tech stack, transcription modes,
resource links, and an open-source licenses dialog.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFrame, QGroupBox, QHBoxLayout, QLabel,
    QPushButton, QTextEdit, QVBoxLayout,
)

from .base_page import BasePage
from ...utils.ffmpeg import get_ffmpeg_version, is_ffmpeg_available
from ...utils.system_info import (
    get_app_version, get_pytorch_info, get_python_version,
    get_transformers_version,
)


REPO_URL = "https://github.com/AGE-T/VVoice-dev"

# (label, description) - reflects the actual pipeline tech stack
TECH_STACK = [
    ("Python",            "Application runtime (3.12+)"),
    ("PySide6 / Qt6",     "Cross-platform desktop GUI"),
    ("PyTorch (CUDA)",    "Tensor compute + GPU inference"),
    ("Transformers",      "HuggingFace model loading (Whisper fallback)"),
    ("faster-whisper",    "CTranslate2 Whisper inference (primary ASR engine)"),
    ("Pyannote.audio",    "Speaker diarization (3.1)"),
    ("Silero VAD",        "Voice Activity Detection (torch.hub)"),
    ("HuggingFace Hub",   "Model download + cache"),
    ("sounddevice",       "Live mode microphone capture"),
    ("librosa + soundfile", "Audio loading + resampling"),
    ("FFmpeg",            "Audio extraction from video files"),
    ("python-docx",       "DOCX export"),
]

# (label, url) - all point to the new repo
LINKS = [
    ("Documentation",       f"{REPO_URL}#readme"),
    ("Report an Issue",     f"{REPO_URL}/issues"),
    ("Check for Updates",   f"{REPO_URL}/releases"),
    ("Source Code",         REPO_URL),
]

# (component, license description) - only components actually used
LICENSES = [
    ("VibeVoice Studio",          "MIT License - see LICENSE file in the repository."),
    ("PySide6 / Qt6",             "LGPL v3 (Qt). PySide6 is dual-licensed for distribution."),
    ("PyTorch",                   "BSD-style license."),
    ("Transformers",              "Apache License 2.0."),
    ("faster-whisper",            "MIT License."),
    ("CTranslate2",               "MIT License."),
    ("HuggingFace Hub",           "Apache License 2.0."),
    ("Pyannote.audio",            "MIT License."),
    ("Silero VAD",                "MIT License."),
    ("python-docx",               "MIT License."),
    ("FFmpeg",                    "LGPL v2.1+ (configure with --enable-gpl for GPL)."),
    ("OpenAI Whisper",            "MIT License."),
]

# The single transcription mode shown on the About page (since V2.1,
# RemoveMOSS-Complete — the legacy MOSS End-to-End and Whisper Only modes
# were removed; Whisper + Diarization now covers all use cases).
TRANSCRIPTION_MODES = [
    {
        "icon": "lightning",
        "name": "Whisper + Diarization",
        "flow": "VAD -> Whisper -> Pyannote",
        "desc": "Best accuracy. faster-whisper CT2 for transcription with "
                "word-level timestamps + Pyannote 3.1 for speaker "
                "identification. Word-level speaker assignment via the M2 "
                "algorithm.",
        "req": "Needs HF token",
        "req_color": "#f59e0b",
    },
]


class AboutPage(BasePage):
    """About VibeVoice Studio - identity, pipeline, modes, tech, links, licenses."""

    def __init__(self, ctx):
        super().__init__(ctx, "About VibeVoice Studio",
                         "Version, pipeline architecture, and credits")

        # ---- Hero card ----------------------------------------------------
        self.content_layout.addWidget(self._build_hero())

        # ---- Pipeline architecture section --------------------------------
        self.content_layout.addWidget(self._build_pipeline_section())

        # ---- Two-column row: tech stack | transcription modes -------------
        row = QHBoxLayout()
        row.addWidget(self._build_tech_stack(), 1)
        row.addWidget(self._build_modes(), 1)
        self.content_layout.addLayout(row)

        # ---- Resource links ----------------------------------------------
        links_group = QGroupBox("Resources")
        links_layout = QHBoxLayout(links_group)
        for label, url in LINKS:
            btn = QPushButton(label)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, u=url: self._open_url(u))
            links_layout.addWidget(btn)
        links_layout.addStretch()
        self.content_layout.addWidget(links_group)

        # ---- Licenses button ---------------------------------------------
        license_row = QHBoxLayout()
        license_row.addStretch()
        self._licenses_btn = QPushButton("View Licenses")
        self._licenses_btn.setCursor(Qt.PointingHandCursor)
        self._licenses_btn.clicked.connect(self._show_licenses)
        license_row.addWidget(self._licenses_btn)
        license_row.addStretch()
        self.content_layout.addLayout(license_row)

        # ---- Credits ------------------------------------------------------
        credits = QLabel(
            "Built for the open-source speech community. "
            "Thanks to the Whisper, Pyannote, and Silero teams."
        )
        credits.setWordWrap(True)
        credits.setAlignment(Qt.AlignCenter)
        credits.setStyleSheet("color: #6b7280; font-size: 10px; padding: 12px 0;")
        self.content_layout.addWidget(credits)

        self.content_layout.addStretch()

    # ----- UI builders ------------------------------------------------------
    def _build_hero(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("heroCard")
        frame.setStyleSheet(
            "QFrame#heroCard { background-color: #161b22; "
            "border: 1px solid #21262d; border-radius: 12px; }"
        )
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(6)

        icon = QLabel("V")
        icon.setStyleSheet(
            "font-size: 36px; font-weight: bold; color: #10b981; "
            "background-color: #0d1117; border-radius: 12px; padding: 8px 16px;"
        )
        icon.setAlignment(Qt.AlignCenter)
        icon.setFixedHeight(64)
        layout.addWidget(icon)

        title = QLabel("VibeVoice Studio")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 21px; font-weight: bold; color: #c9d1d9;")
        layout.addWidget(title)

        try:
            version_str = get_app_version()
        except Exception:
            version_str = "1.0.0"
        version = QLabel(f"Version {version_str}")
        version.setAlignment(Qt.AlignCenter)
        version.setStyleSheet("color: #10b981; font-size: 11px; font-weight: bold;")
        layout.addWidget(version)

        desc = QLabel(
            "A pipeline-based offline speech studio. Transcribe audio and video "
            "with VAD, ASR, alignment, and speaker diarization - completely on "
            "your own GPU."
        )
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("color: #8b949e; font-size: 11px; padding: 6px 24px;")
        layout.addWidget(desc)
        return frame

    def _build_pipeline_section(self) -> QGroupBox:
        """Show the 5-stage pipeline architecture as a visual flow."""
        group = QGroupBox("Pipeline Architecture")
        layout = QVBoxLayout(group)
        layout.setSpacing(10)

        intro = QLabel(
            "Every transcription runs through a 5-stage pipeline. "
            "Each stage is a swappable engine with a common interface."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #8b949e; font-size: 10px;")
        layout.addWidget(intro)

        # Pipeline flow - 5 stages in a horizontal row
        stages = [
            ("VAD",        "Silero VAD",        "#10b981"),
            ("ASR",        "Whisper Turbo",     "#60a5fa"),
            ("Alignment",  "Pass-through",     "#a78bfa"),
            ("Speaker",    "Pyannote 3.1",      "#f59e0b"),
            ("Export",     "TXT/SRT/JSON/...",  "#34d399"),
        ]

        flow_layout = QHBoxLayout()
        flow_layout.setSpacing(4)
        for i, (stage_name, engine_name, color) in enumerate(stages):
            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{ background-color: #0d1117; "
                f"border: 1px solid {color}33; border-radius: 8px; }}"
            )
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 6, 8, 6)
            card_layout.setSpacing(2)

            stage_lbl = QLabel(stage_name)
            stage_lbl.setStyleSheet(
                f"color: {color}; font-size: 9px; font-weight: bold; "
                "background: transparent;"
            )
            stage_lbl.setAlignment(Qt.AlignCenter)
            card_layout.addWidget(stage_lbl)

            engine_lbl = QLabel(engine_name)
            engine_lbl.setStyleSheet(
                "color: #c9d1d9; font-size: 9px; background: transparent;"
            )
            engine_lbl.setAlignment(Qt.AlignCenter)
            engine_lbl.setWordWrap(True)
            card_layout.addWidget(engine_lbl)

            flow_layout.addWidget(card, 1)

            # Arrow between stages (except after the last)
            if i < len(stages) - 1:
                arrow = QLabel(">")
                arrow.setStyleSheet("color: #484f58; font-size: 14px; background: transparent;")
                arrow.setAlignment(Qt.AlignCenter)
                flow_layout.addWidget(arrow, 0)

        layout.addLayout(flow_layout)
        return group

    def _build_tech_stack(self) -> QGroupBox:
        group = QGroupBox("Tech Stack")
        layout = QVBoxLayout(group)
        layout.setSpacing(4)

        # Live runtime info
        try:
            py = get_python_version()
        except Exception:
            py = "?"
        try:
            pt = get_pytorch_info() or {}
        except Exception:
            pt = {}
        try:
            tf = get_transformers_version()
        except Exception:
            tf = "Not installed"
        try:
            ff = get_ffmpeg_version()
            ff_label = ff if (ff and is_ffmpeg_available()) else "Not installed"
        except Exception:
            ff_label = "Not installed"

        for label, val in [
            ("Python",       py),
            ("PyTorch",      pt.get("version", "Not installed")),
            ("Transformers", tf),
            ("FFmpeg",       ff_label),
        ]:
            row = QHBoxLayout()
            k = QLabel(label)
            k.setStyleSheet("color: #8b949e; font-size: 10px;")
            v = QLabel(str(val))
            v.setStyleSheet("color: #c9d1d9; font-size: 10px;")
            v.setAlignment(Qt.AlignRight)
            row.addWidget(k)
            row.addStretch()
            row.addWidget(v)
            layout.addLayout(row)

        layout.addSpacing(6)
        sep = QLabel("Pipeline components:")
        sep.setStyleSheet("color: #6b7280; font-size: 10px; font-weight: bold;")
        layout.addWidget(sep)
        for name, _desc in TECH_STACK:
            l = QLabel(f"- {name}")
            l.setStyleSheet("color: #c9d1d9; font-size: 10px; padding-left: 8px;")
            layout.addWidget(l)
        return group

    def _build_modes(self) -> QGroupBox:
        """Show the 3 transcription modes."""
        group = QGroupBox("Transcription Modes")
        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        for mode in TRANSCRIPTION_MODES:
            card = QFrame()
            card.setStyleSheet(
                "QFrame { background-color: #0d1117; "
                "border: 1px solid #21262d; border-radius: 8px; }"
            )
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 8, 10, 8)
            card_layout.setSpacing(3)

            # Mode name + badge in a row
            top_row = QHBoxLayout()
            top_row.setSpacing(6)
            name_lbl = QLabel(mode["name"])
            name_lbl.setStyleSheet(
                "color: #e5e7eb; font-size: 11px; font-weight: bold; "
                "background: transparent;"
            )
            top_row.addWidget(name_lbl)
            top_row.addStretch()

            req_lbl = QLabel(mode["req"])
            req_lbl.setStyleSheet(
                f"color: {mode['req_color']}; font-size: 9px; font-weight: 600; "
                "background: transparent;"
            )
            top_row.addWidget(req_lbl)
            card_layout.addLayout(top_row)

            # Engine flow
            flow_lbl = QLabel(mode["flow"])
            flow_lbl.setStyleSheet(
                "color: #60a5fa; font-size: 9px; font-family: monospace; "
                "background: transparent;"
            )
            card_layout.addWidget(flow_lbl)

            # Description
            desc_lbl = QLabel(mode["desc"])
            desc_lbl.setStyleSheet("color: #8b949e; font-size: 9px; background: transparent;")
            desc_lbl.setWordWrap(True)
            card_layout.addWidget(desc_lbl)

            layout.addWidget(card)

        return group

    # ----- Behaviors --------------------------------------------------------
    def _open_url(self, url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))

    def _show_licenses(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Open-Source Licenses")
        dlg.resize(640, 480)
        layout = QVBoxLayout(dlg)

        text = QTextEdit()
        text.setReadOnly(True)
        text.setStyleSheet(
            "background-color: #161b22; color: #c9d1d9; "
            "font-family: 'Cascadia Code','Consolas',monospace; font-size: 10px;"
        )
        lines = []
        for name, license_desc in LICENSES:
            lines.append(f"--- {name} ---")
            lines.append(license_desc)
            lines.append("")
        text.setPlainText("\n".join(lines))
        layout.addWidget(text, 1)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        btns.rejected.connect(dlg.reject)
        btns.accepted.connect(dlg.accept)
        layout.addWidget(btns)
        dlg.exec()

    def refresh(self) -> None:
        self.log("About page refreshed")
