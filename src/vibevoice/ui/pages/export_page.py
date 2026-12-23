"""
VibeVoice Studio — Export Page

Export the current transcript (held on the AppContext as `last_transcript`)
to a variety of formats: TXT, DOCX, PDF, Markdown, SRT, VTT, CSV, JSON, and
the system clipboard.

Optional dependencies (python-docx, reportlab) are imported lazily so the
page still works without them — the user gets a clear error message if they
pick a format whose library is missing.
"""
from __future__ import annotations

import csv
import io
import json
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QTextEdit, QVBoxLayout,
)

from .base_page import BasePage


# (id, icon, label, extension, description) — used to build the format grid
# and to drive the export button behavior.
EXPORT_FORMATS = [
    ("txt",  "📝", "Plain Text",      ".txt",  "Simple plain-text transcript"),
    ("docx", "📄", "Word Document",   ".docx", "Microsoft Word (.docx)"),
    ("pdf",  "📕", "PDF Document",    ".pdf",  "Portable Document Format"),
    ("md",   "📑", "Markdown",        ".md",   "GitHub-flavored Markdown"),
    ("srt",  "🎬", "SubRip Subtitle", ".srt",  "Subtitle format with timestamps"),
    ("vtt",  "🌐", "WebVTT",          ".vtt",  "Web video text tracks"),
    ("csv",  "📊", "CSV",             ".csv",  "Spreadsheet of segments"),
    ("json", "🔧", "JSON",            ".json", "Structured JSON data"),
    ("clip", "📋", "Clipboard",       "",      "Copy to system clipboard"),
]


# ---------------------------------------------------------------------------
# Timestamp helpers (SRT uses comma, VTT uses period as ms separator).
# ---------------------------------------------------------------------------
def fmt_srt_timestamp(seconds: float) -> str:
    """Convert seconds → SRT timestamp: HH:MM:SS,mmm"""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    s = (total_ms // 1000) % 60
    m = (total_ms // 60000) % 60
    h = total_ms // 3600000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt_timestamp(seconds: float) -> str:
    """Convert seconds → VTT timestamp: HH:MM:SS.mmm"""
    if seconds is None or seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    s = (total_ms // 1000) % 60
    m = (total_ms // 60000) % 60
    h = total_ms // 3600000
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# ---------------------------------------------------------------------------
# Segment access — handles both dicts and dataclass-like objects.
# ---------------------------------------------------------------------------
def _seg_get(seg, key, default=None):
    if isinstance(seg, dict):
        return seg.get(key, default)
    return getattr(seg, key, default)


# ---------------------------------------------------------------------------
# Format builders. Each returns either a `str` (text-based formats) or
# `bytes` (binary formats like DOCX/PDF). The Export button decides what to
# do based on the format id.
# ---------------------------------------------------------------------------
def build_txt(text, segments, include_timestamps, include_speakers) -> str:
    if not segments or (not include_timestamps and not include_speakers):
        return text or ""
    lines = []
    for seg in segments:
        prefix = ""
        if include_speakers:
            spk = _seg_get(seg, "speaker", "") or ""
            if spk:
                prefix += f"[{spk}] "
        if include_timestamps:
            start = _seg_get(seg, "start", 0.0) or 0.0
            prefix += f"{fmt_srt_timestamp(start)} "
        lines.append(prefix + (_seg_get(seg, "text", "") or "").strip())
    return "\n".join(lines)


def build_markdown(filename, text, segments, include_timestamps, include_speakers) -> str:
    out = [f"# Transcript: {filename or 'Untitled'}", ""]
    if segments and (include_timestamps or include_speakers):
        for seg in segments:
            prefix = ""
            if include_speakers:
                spk = _seg_get(seg, "speaker", "") or ""
                if spk:
                    prefix += f"**{spk}** "
            if include_timestamps:
                start = _seg_get(seg, "start", 0.0) or 0.0
                end = _seg_get(seg, "end", 0.0) or 0.0
                prefix += f"`{fmt_srt_timestamp(start)} → {fmt_srt_timestamp(end)}` "
            out.append(f"- {prefix}{(_seg_get(seg, 'text', '') or '').strip()}")
    else:
        out.append(text or "")
    return "\n".join(out)


def build_srt(segments) -> str:
    if not segments:
        return ""
    chunks = []
    for i, seg in enumerate(segments, 1):
        start = _seg_get(seg, "start", 0.0) or 0.0
        end = _seg_get(seg, "end", 0.0) or 0.0
        body = (_seg_get(seg, "text", "") or "").strip()
        chunks.append(f"{i}\n{fmt_srt_timestamp(start)} --> {fmt_srt_timestamp(end)}\n{body}\n")
    return "\n".join(chunks)


def build_vtt(segments) -> str:
    chunks = ["WEBVTT", ""]
    if not segments:
        return "\n".join(chunks)
    for i, seg in enumerate(segments, 1):
        start = _seg_get(seg, "start", 0.0) or 0.0
        end = _seg_get(seg, "end", 0.0) or 0.0
        body = (_seg_get(seg, "text", "") or "").strip()
        spk = _seg_get(seg, "speaker", "") or ""
        chunks.append(str(i))
        chunks.append(f"{fmt_vtt_timestamp(start)} --> {fmt_vtt_timestamp(end)}")
        if spk:
            chunks.append(f"<v {spk}>{body}")
        else:
            chunks.append(body)
        chunks.append("")
    return "\n".join(chunks)


def build_csv(segments, include_speakers) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    header = ["index", "start", "end", "text"]
    if include_speakers:
        header.append("speaker")
    writer.writerow(header)
    for i, seg in enumerate(segments or [], 1):
        start = _seg_get(seg, "start", 0.0) or 0.0
        end = _seg_get(seg, "end", 0.0) or 0.0
        row = [i, fmt_srt_timestamp(start), fmt_srt_timestamp(end),
               (_seg_get(seg, "text", "") or "").strip()]
        if include_speakers:
            row.append(_seg_get(seg, "speaker", "") or "")
        writer.writerow(row)
    return out.getvalue()


def build_json(filename, text, segments, model_name: str = "", language: str = "") -> str:
    payload = {
        "filename": filename or "",
        "model": model_name,
        "language": language,
        "text": text or "",
        "segments": [
            {
                "start": _seg_get(s, "start", 0.0) or 0.0,
                "end": _seg_get(s, "end", 0.0) or 0.0,
                "text": _seg_get(s, "text", "") or "",
                "speaker": _seg_get(s, "speaker", "") or "",
            }
            for s in (segments or [])
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_docx(filename, text, segments, include_timestamps, include_speakers) -> bytes:
    try:
        from docx import Document  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "python-docx is not installed.\nInstall it with:  pip install python-docx"
        ) from e
    doc = Document()
    doc.add_heading(f"Transcript: {filename or 'Untitled'}", level=1)
    if segments and (include_timestamps or include_speakers):
        for seg in segments:
            prefix = ""
            if include_speakers:
                spk = _seg_get(seg, "speaker", "") or ""
                if spk:
                    prefix += f"[{spk}] "
            if include_timestamps:
                start = _seg_get(seg, "start", 0.0) or 0.0
                prefix += f"{fmt_srt_timestamp(start)} "
            doc.add_paragraph(prefix + (_seg_get(seg, "text", "") or "").strip())
    else:
        for line in (text or "").split("\n"):
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def build_pdf(filename, text, segments, include_timestamps, include_speakers) -> bytes:
    try:
        from reportlab.lib.pagesizes import letter  # type: ignore
        from reportlab.lib.styles import getSampleStyleSheet  # type: ignore
        from reportlab.lib.units import inch  # type: ignore
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "reportlab is not installed.\nInstall it with:  pip install reportlab"
        ) from e
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch)
    styles = getSampleStyleSheet()
    story = [Paragraph(f"Transcript: {filename or 'Untitled'}", styles["Title"]),
             Spacer(1, 0.2 * inch)]

    def _esc(s: str) -> str:
        return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    if segments and (include_timestamps or include_speakers):
        for seg in segments:
            prefix = ""
            if include_speakers:
                spk = _seg_get(seg, "speaker", "") or ""
                if spk:
                    prefix += f"[{spk}] "
            if include_timestamps:
                start = _seg_get(seg, "start", 0.0) or 0.0
                prefix += f"{fmt_srt_timestamp(start)} "
            body = prefix + (_seg_get(seg, "text", "") or "").strip()
            story.append(Paragraph(_esc(body), styles["BodyText"]))
    else:
        for line in (text or "").split("\n"):
            story.append(Paragraph(_esc(line), styles["BodyText"]))
    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Export Page
# ---------------------------------------------------------------------------
class ExportPage(BasePage):
    """Export the current transcript to one of nine formats."""

    def __init__(self, ctx):
        super().__init__(ctx, "Export Transcript",
                         "Convert your transcript to any format")

        self._format: str = "txt"
        self._format_buttons: dict[str, QPushButton] = {}

        # Source summary card
        self.content_layout.addWidget(self._build_source_card())

        # Format grid
        self.content_layout.addWidget(self._build_format_grid())

        # Options row
        self.content_layout.addWidget(self._build_options())

        # Live preview + Export button
        self.content_layout.addWidget(self._build_preview(), 1)

        # Subscribe to transcript availability so we refresh automatically.
        try:
            self.ctx.subscribe("transcript_available", self._update_preview)
        except Exception:
            pass

        self._update_preview()

    # ----- UI builders ------------------------------------------------------
    def _build_source_card(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)
        title = QLabel("Source Transcript")
        title.setStyleSheet("font-weight: bold; font-size: 10px; color: #10b981;")
        layout.addWidget(title)
        self._source_label = QLabel("No transcript loaded. Run a transcription first.")
        self._source_label.setWordWrap(True)
        self._source_label.setStyleSheet("color: #c9d1d9;")
        layout.addWidget(self._source_label)
        return frame

    def _build_format_grid(self) -> QGroupBox:
        group = QGroupBox("Export Format")
        grid = QGridLayout(group)
        grid.setSpacing(8)
        cols = 3
        for i, (fmt_id, icon, label, _ext, desc) in enumerate(EXPORT_FORMATS):
            r, c = i // cols, i % cols
            btn = QPushButton(f"{icon}  {label}\n{desc}")
            btn.setCheckable(True)
            btn.setMinimumHeight(64)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, f=fmt_id: self._select_format(f))
            grid.addWidget(btn, r, c)
            self._format_buttons[fmt_id] = btn
        self._format_buttons["txt"].setChecked(True)
        return group

    def _build_options(self) -> QGroupBox:
        group = QGroupBox("Options")
        layout = QHBoxLayout(group)
        self._opt_timestamps = QCheckBox("Include timestamps")
        self._opt_timestamps.setChecked(True)
        self._opt_timestamps.toggled.connect(self._update_preview)
        layout.addWidget(self._opt_timestamps)
        self._opt_speakers = QCheckBox("Include speakers")
        self._opt_speakers.toggled.connect(self._update_preview)
        layout.addWidget(self._opt_speakers)
        layout.addStretch()
        return group

    def _build_preview(self) -> QGroupBox:
        group = QGroupBox("Live Preview")
        layout = QVBoxLayout(group)
        self._preview = QTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setStyleSheet(
            "background-color: #161b22; color: #c9d1d9; "
            "font-family: 'Cascadia Code','Consolas',monospace; font-size: 10px;"
        )
        layout.addWidget(self._preview, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self._export_btn = QPushButton("⬇  Export")
        self._export_btn.setObjectName("primaryButton")
        self._export_btn.setMinimumHeight(36)
        self._export_btn.setMinimumWidth(140)
        self._export_btn.setCursor(Qt.PointingHandCursor)
        self._export_btn.clicked.connect(self._do_export)
        btn_row.addWidget(self._export_btn)
        layout.addLayout(btn_row)
        return group

    # ----- Behavior ---------------------------------------------------------
    def _select_format(self, fmt: str) -> None:
        self._format = fmt
        for k, btn in self._format_buttons.items():
            btn.setChecked(k == fmt)
        self._update_preview()

    def _current_transcript(self) -> tuple[str, list, str]:
        return (
            self.ctx.last_transcript or "",
            self.ctx.last_segments or [],
            self.ctx.last_filename or "",
        )

    def _build_preview_text(self) -> str:
        text, segments, filename = self._current_transcript()
        if not text and not segments:
            return "(no transcript — run a transcription first)"
        ts = self._opt_timestamps.isChecked()
        sp = self._opt_speakers.isChecked()
        f = self._format
        if f == "txt":
            return build_txt(text, segments, ts, sp)
        if f == "md":
            return build_markdown(filename, text, segments, ts, sp)
        if f == "srt":
            return build_srt(segments)
        if f == "vtt":
            return build_vtt(segments)
        if f == "csv":
            return build_csv(segments, sp)
        if f == "json":
            return build_json(filename, text, segments)
        if f == "docx":
            return ("[DOCX is a binary format — preview not available.\n"
                    "Click Export to generate the .docx file.]")
        if f == "pdf":
            return ("[PDF is a binary format — preview not available.\n"
                    "Click Export to generate the .pdf file.]")
        if f == "clip":
            return build_txt(text, segments, ts, sp)
        return text or ""

    def _update_preview(self, *args) -> None:
        try:
            self._preview.setPlainText(self._build_preview_text())
        except Exception as e:
            self._preview.setPlainText(f"Preview error: {e}")

        text, segments, filename = self._current_transcript()
        if text or segments:
            self._source_label.setText(
                f"<b>File:</b> {filename or 'Untitled'} &nbsp;&nbsp; "
                f"<b>Characters:</b> {len(text)} &nbsp;&nbsp; "
                f"<b>Segments:</b> {len(segments)}"
            )
        else:
            self._source_label.setText("No transcript loaded. Run a transcription first.")

    def _do_export(self) -> None:
        text, segments, filename = self._current_transcript()
        if not text and not segments:
            QMessageBox.information(
                self, "Nothing to export",
                "Run a transcription first — there is no transcript to export."
            )
            return
        ts = self._opt_timestamps.isChecked()
        sp = self._opt_speakers.isChecked()

        meta = next((f for f in EXPORT_FORMATS if f[0] == self._format), None)
        if not meta:
            return
        fmt_id, _icon, label, ext, _desc = meta

        # Clipboard shortcut
        if fmt_id == "clip":
            try:
                content = build_txt(text, segments, ts, sp)
                QGuiApplication.clipboard().setText(content)
                self.log("Copied transcript to clipboard")
                QMessageBox.information(self, "Copied",
                                        "Transcript copied to system clipboard.")
            except Exception as e:
                QMessageBox.critical(self, "Export failed", str(e))
            return

        # Suggested filename
        base = filename or "transcript"
        if "." in base:
            base = base.rsplit(".", 1)[0]
        suggested = f"{base}{ext}"
        filter_str = f"{label} (*{ext});;All Files (*.*)"
        path, _ = QFileDialog.getSaveFileName(self, "Export Transcript",
                                              suggested, filter_str)
        if not path:
            return

        try:
            if fmt_id == "txt":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(build_txt(text, segments, ts, sp))
            elif fmt_id == "md":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(build_markdown(filename, text, segments, ts, sp))
            elif fmt_id == "srt":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(build_srt(segments))
            elif fmt_id == "vtt":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(build_vtt(segments))
            elif fmt_id == "csv":
                with open(path, "w", encoding="utf-8", newline="") as f:
                    f.write(build_csv(segments, sp))
            elif fmt_id == "json":
                with open(path, "w", encoding="utf-8") as f:
                    f.write(build_json(filename, text, segments))
            elif fmt_id == "docx":
                with open(path, "wb") as f:
                    f.write(build_docx(filename, text, segments, ts, sp))
            elif fmt_id == "pdf":
                with open(path, "wb") as f:
                    f.write(build_pdf(filename, text, segments, ts, sp))
            self.log(f"Exported transcript → {path}")
            QMessageBox.information(self, "Export complete",
                                    f"Transcript exported to:\n{path}")
        except RuntimeError as e:
            # Missing optional dependency (python-docx / reportlab)
            QMessageBox.critical(self, "Missing dependency", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Export failed",
                                 f"Could not write file:\n{e}")

    # ----- BasePage hook ----------------------------------------------------
    def refresh(self) -> None:
        self._update_preview()
