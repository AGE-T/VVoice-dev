"""VibeVoice Studio — Export Engine

Converts transcript segments to various file formats.
Supports: TXT, SRT, JSON, VTT, CSV, Markdown, DOCX

Known Limitations:
-----------------
Current implementation assumptions:
- DOCX export requires python-docx to be installed
- PDF export not implemented in v1.0 (requires reportlab)
- All formats are string-based (no streaming export)
- Export is synchronous (blocks the calling thread)

Expected issues:
- Very large transcripts (>1000 segments) may be slow to export
- DOCX export may fail if python-docx is not installed
- Character encoding is UTF-8 (may cause issues in older Windows apps)
- No export progress reporting (export is fast enough not to need it)

v2.0 planned improvements:
- PDF export (reportlab)
- Streaming export for very large transcripts
- User-customizable export templates
- Batch export (all formats at once)
"""
from __future__ import annotations

from typing import Optional
from ..types import TranscriptSegment, EngineInfo
from ..engines import ExportEngine, EngineLoadError, EngineRuntimeError


class MultiFormatExportEngine(ExportEngine):
    """Multi-format export engine.

    Supports: TXT, SRT, JSON, VTT, CSV, Markdown, DOCX
    """

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Multi-format Export",
            version="1.0",
            device="cpu",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,  # Language-agnostic
        )

    def initialize(self) -> None:
        pass  # No initialization needed

    def load(self) -> None:
        pass  # No model to load

    def unload(self) -> None:
        pass  # Nothing to unload

    def is_ready(self) -> bool:
        return True

    def export(self, segments: list[TranscriptSegment],
               full_text: str, fmt: str) -> str:
        """Export transcript to the given format.

        Args:
            segments: Final TranscriptSegments
            full_text: Complete transcript text
            fmt: "txt", "srt", "json", "vtt", "csv", "md", "docx"

        Returns:
            File contents as string (or file path for DOCX).
        """
        fmt = fmt.lower().strip()

        if fmt == "txt":
            return self._to_txt(segments, full_text)
        elif fmt == "srt":
            return self._to_srt(segments)
        elif fmt == "json":
            return self._to_json(segments, full_text)
        elif fmt == "vtt":
            return self._to_vtt(segments)
        elif fmt == "csv":
            return self._to_csv(segments)
        elif fmt == "md" or fmt == "markdown":
            return self._to_markdown(segments)
        elif fmt == "docx":
            return self._to_docx(segments, full_text)
        else:
            raise EngineRuntimeError(f"Unsupported export format: {fmt}")

    def _to_txt(self, segments: list[TranscriptSegment], full_text: str) -> str:
        """Plain text export."""
        if full_text:
            return full_text
        return " ".join(s.text for s in segments if s.text).strip()

    def _to_srt(self, segments: list[TranscriptSegment]) -> str:
        """SRT subtitle format."""
        lines = []
        for i, seg in enumerate(segments, start=1):
            start = self._srt_ts(seg.start)
            end = self._srt_ts(seg.end)
            lines.append(str(i))
            lines.append(f"{start} --> {end}")
            if seg.speaker:
                lines.append(f"{seg.speaker}: {seg.text}")
            else:
                lines.append(seg.text)
            lines.append("")
        return "\n".join(lines)

    def _to_json(self, segments: list[TranscriptSegment], full_text: str) -> str:
        """JSON format with full metadata."""
        import json
        return json.dumps({
            "text": full_text,
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "speaker": s.speaker,
                    "words": s.words,
                    "language": s.language,
                    "confidence": s.confidence,
                }
                for s in segments
            ],
        }, indent=2, ensure_ascii=False)

    def _to_vtt(self, segments: list[TranscriptSegment]) -> str:
        """WebVTT format."""
        lines = ["WEBVTT", ""]
        for seg in segments:
            start = self._vtt_ts(seg.start)
            end = self._vtt_ts(seg.end)
            lines.append(f"{start} --> {end}")
            if seg.speaker:
                lines.append(f"<v {seg.speaker}>{seg.text}")
            else:
                lines.append(seg.text)
            lines.append("")
        return "\n".join(lines)

    def _to_csv(self, segments: list[TranscriptSegment]) -> str:
        """CSV format with language + confidence columns."""
        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["start", "end", "speaker", "text", "language", "confidence"])
        for seg in segments:
            writer.writerow([
                seg.start,
                seg.end,
                seg.speaker or "",
                seg.text,
                seg.language or "",
                "" if seg.confidence is None else seg.confidence,
            ])
        return output.getvalue()

    def _to_markdown(self, segments: list[TranscriptSegment]) -> str:
        """Markdown format."""
        lines = ["# Transcript", ""]
        lines.append("---")
        lines.append("")
        for seg in segments:
            speaker = seg.speaker or "Speaker"
            ts = self._fmt_ts(seg.start)
            lines.append(f"**{speaker}** [{ts}]: {seg.text}")
            lines.append("")
        return "\n".join(lines)

    def _to_docx(self, segments: list[TranscriptSegment], full_text: str) -> str:
        """DOCX format — returns file path (binary format).

        Requires python-docx to be installed.
        """
        try:
            from docx import Document
            from docx.shared import Pt, RGBColor
        except ImportError:
            raise EngineRuntimeError(
                "python-docx is not installed.\n"
                "Run: pip install python-docx"
            )

        import tempfile
        import os

        doc = Document()

        # Title
        title = doc.add_heading("Transcript", level=1)

        # Segments
        for seg in segments:
            speaker = seg.speaker or "Speaker"
            ts = self._fmt_ts(seg.start)

            # Speaker label (bold)
            p = doc.add_paragraph()
            run = p.add_run(f"{speaker} [{ts}]: ")
            run.bold = True
            run.font.color.rgb = RGBColor(0x10, 0x98, 0x81)  # Emerald

            # Text
            p.add_run(seg.text)

        # Save to temp file
        fd, path = tempfile.mkstemp(suffix=".docx", prefix="vibevoice_")
        os.close(fd)
        doc.save(path)

        return path  # Return file path (caller handles the file)

    @staticmethod
    def _srt_ts(seconds: float) -> str:
        s = max(0.0, float(seconds))
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        sec = int(s % 60)
        ms = int((s - int(s)) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

    @staticmethod
    def _vtt_ts(seconds: float) -> str:
        s = max(0.0, float(seconds))
        h = int(s // 3600)
        m = int((s % 3600) // 60)
        sec = int(s % 60)
        ms = int((s - int(s)) * 1000)
        return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"

    @staticmethod
    def _fmt_ts(seconds: float) -> str:
        s = max(0.0, float(seconds))
        m = int(s // 60)
        sec = int(s % 60)
        return f"{m:02d}:{sec:02d}"
