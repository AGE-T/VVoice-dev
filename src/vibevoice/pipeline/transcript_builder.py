"""
VibeVoice Studio — Transcript Builder

Merges, formats, and structures the final transcript from pipeline segments.
Single source of truth for display and export.
"""
from __future__ import annotations

from typing import Optional
from .types import TranscriptSegment, Transcript


class TranscriptBuilder:
    """Builds the final Transcript from pipeline segments.

    The segments are already enriched by ASR, Alignment, and Speaker stages.
    This builder just assembles them into a Transcript object and provides
    formatting helpers for display and export.
    """

    @staticmethod
    def build(
        segments: list[TranscriptSegment],
        language: Optional[str] = None,
        duration_seconds: float = 0.0,
        processing_seconds: float = 0.0,
        engine_name: str = "",
        source_file: str = "",
        stage_timings: Optional[dict] = None,
    ) -> Transcript:
        """Build the final transcript from segments."""
        full_text = " ".join(s.text for s in segments if s.text).strip()

        return Transcript(
            segments=segments,
            full_text=full_text,
            language=language,
            duration_seconds=duration_seconds,
            processing_seconds=processing_seconds,
            engine_name=engine_name,
            source_file=source_file,
            stage_timings=stage_timings or {},
        )

    @staticmethod
    def to_display(segments: list[TranscriptSegment]) -> str:
        """Format segments for UI display (plain text, no markers)."""
        return " ".join(s.text for s in segments if s.text).strip()

    @staticmethod
    def to_srt(segments: list[TranscriptSegment]) -> str:
        """Format segments as SRT subtitles."""
        lines = []
        for i, seg in enumerate(segments, start=1):
            start = _srt_timestamp(seg.start)
            end = _srt_timestamp(seg.end)
            lines.append(str(i))
            lines.append(f"{start} --> {end}")
            if seg.speaker:
                lines.append(f"{seg.speaker}: {seg.text}")
            else:
                lines.append(seg.text)
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def to_json(segments: list[TranscriptSegment], full_text: str,
                metadata: dict) -> str:
        """Format as JSON."""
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
                }
                for s in segments
            ],
            "metadata": metadata,
        }, indent=2, ensure_ascii=False)

    @staticmethod
    def to_vtt(segments: list[TranscriptSegment]) -> str:
        """Format as WebVTT."""
        lines = ["WEBVTT", ""]
        for seg in segments:
            start = _vtt_timestamp(seg.start)
            end = _vtt_timestamp(seg.end)
            lines.append(f"{start} --> {end}")
            if seg.speaker:
                lines.append(f"<v {seg.speaker}>{seg.text}")
            else:
                lines.append(seg.text)
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def to_csv(segments: list[TranscriptSegment]) -> str:
        """Format as CSV."""
        import csv
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["start", "end", "speaker", "text"])
        for seg in segments:
            writer.writerow([seg.start, seg.end, seg.speaker or "", seg.text])
        return output.getvalue()

    @staticmethod
    def to_markdown(segments: list[TranscriptSegment], metadata: dict) -> str:
        """Format as Markdown."""
        lines = ["# Transcript", ""]
        if metadata:
            for k, v in metadata.items():
                lines.append(f"**{k}**: {v}")
            lines.append("")
        lines.append("---")
        lines.append("")
        for seg in segments:
            speaker = seg.speaker or "Speaker"
            ts = _fmt_timestamp(seg.start)
            lines.append(f"**{speaker}** [{ts}]: {seg.text}")
            lines.append("")
        return "\n".join(lines)


def _srt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s - int(s)) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _vtt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s - int(s)) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d}.{ms:03d}"


def _fmt_timestamp(seconds: float) -> str:
    s = max(0.0, float(seconds))
    m = int(s // 60)
    sec = int(s % 60)
    return f"{m:02d}:{sec:02d}"
