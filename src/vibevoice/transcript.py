"""Transcripts as people read them: speaker turns, names and files.

A segment is a dict: start, end, text, speaker, and optionally words,
language, confidence.
"""
from __future__ import annotations

import csv
import html
import io
import json

# (key, what the user sees, uses the "times" option)
FORMATS = [
    ("docx", "Word document", True),
    ("txt", "Plain text", True),
    ("srt", "Subtitles (SRT)", False),
    ("vtt", "Subtitles for web pages (VTT)", False),
    ("csv", "Table (CSV)", False),
    ("md", "Markdown", True),
    ("json", "All data with word times (JSON)", False),
]

LANGUAGE_NAMES = {
    "auto": "Automatic", "hu": "Hungarian", "en": "English",
    "de": "German", "bg": "Bulgarian", "hr": "Croatian", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "et": "Estonian", "fi": "Finnish", "fr": "French", "el": "Greek",
    "it": "Italian", "lv": "Latvian", "lt": "Lithuanian", "mt": "Maltese", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sk": "Slovak",
    "sl": "Slovenian", "es": "Spanish", "sv": "Swedish", "uk": "Ukrainian",
}

COLORS = ["#A78BFA", "#FB923C", "#34D399", "#60A5FA", "#F472B6", "#FBBF24"]

_PARAGRAPH = 600  # characters; a longer turn is split at the end of a sentence


def clock(seconds: float) -> str:
    """1:02:05, or 2:05 below an hour."""
    s = int(max(0.0, float(seconds or 0)))
    h, m = s // 3600, s % 3600 // 60
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


def subtitle_time(seconds: float, separator: str) -> str:
    ms = round(max(0.0, float(seconds or 0)) * 1000)
    s, ms = divmod(ms, 1000)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}{separator}{ms:03d}"


def with_names(segments: list, names: dict | None) -> list:
    """The segments with the names that the user gave to the speakers."""
    names = names or {}
    return [{**s, "speaker": names.get(s.get("speaker")) or s.get("speaker")} for s in segments]


def speakers(segments: list) -> dict[str, float]:
    """Speaker -> seconds of speech, the one who speaks most comes first."""
    total: dict[str, float] = {}
    for s in segments:
        if s.get("speaker"):
            total[s["speaker"]] = total.get(s["speaker"], 0.0) + s["end"] - s["start"]
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def paragraphs(segments: list) -> list[dict]:
    """Joins what one speaker says without interruption."""
    out: list[dict] = []
    for s in segments:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        last = out[-1] if out else None
        same = last is not None and last["speaker"] == s.get("speaker")
        if same and not (len(last["text"]) > _PARAGRAPH and last["text"][-1] in ".?!…"):
            last["text"] += " " + text
            last["end"] = s["end"]
        else:
            out.append({"start": s["start"], "end": s["end"], "text": text,
                        "speaker": s.get("speaker"), "new_speaker": not same})
    return out


def to_html(segments: list) -> str:
    color: dict[str, str] = {}
    for name in speakers(segments):
        color[name] = COLORS[len(color) % len(COLORS)]
    out = []
    for p in paragraphs(segments):
        head = f'<span style="color:#A0A0A0">{clock(p["start"])}</span>'
        if p["speaker"] and p["new_speaker"]:
            head = (f'<span style="color:{color[p["speaker"]]}; font-weight:600">'
                    f'{html.escape(p["speaker"])}</span>&nbsp; {head}')
        out.append(f'<p style="margin:0 0 12px 0">{head}<br>{html.escape(p["text"])}</p>')
    return "".join(out)


def to_text(segments: list, speaker: bool = True, times: bool = False) -> str:
    return "\n\n".join(_head(p, speaker, times, "{}") + p["text"] for p in _shown(segments, speaker))


def render(fmt: str, title: str, segments: list, speaker: bool = True, times: bool = True) -> bytes:
    """The content of an exported file."""
    if fmt == "docx":
        return _docx(title, segments, speaker, times)
    if not speaker and fmt != "json":
        segments = [{**s, "speaker": None} for s in segments]
    if fmt == "txt":
        text = to_text(segments, speaker, times) + "\n"
    elif fmt == "md":
        text = f"# {title}\n\n" + "\n\n".join(
            _head(p, speaker, times, "**{}**") + p["text"] for p in _shown(segments, speaker)) + "\n"
    elif fmt == "srt":
        text = "\n".join(
            f"{i}\n{subtitle_time(s['start'], ',')} --> {subtitle_time(s['end'], ',')}\n"
            f"{s['speaker'] + ': ' if s.get('speaker') else ''}{s['text'].strip()}\n"
            for i, s in enumerate(segments, 1))
    elif fmt == "vtt":
        text = "WEBVTT\n\n" + "\n".join(
            f"{subtitle_time(s['start'], '.')} --> {subtitle_time(s['end'], '.')}\n"
            f"{'<v ' + s['speaker'] + '>' if s.get('speaker') else ''}{s['text'].strip()}\n"
            for s in segments)
    elif fmt == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["start", "end", *(["speaker"] if speaker else []), "text"])
        for s in segments:
            writer.writerow([subtitle_time(s["start"], "."), subtitle_time(s["end"], "."),
                             *([s.get("speaker") or ""] if speaker else []), s["text"].strip()])
        return out.getvalue().encode("utf-8-sig")  # the mark lets Excel show accents
    elif fmt == "json":
        text = json.dumps({"title": title, "text": to_text(segments, False), "segments": segments},
                          indent=2, ensure_ascii=False)
    else:
        raise ValueError(f"Unknown format: {fmt}")
    return text.encode("utf-8")


def _shown(segments: list, speaker: bool) -> list[dict]:
    if not speaker:
        segments = [{**s, "speaker": None} for s in segments]
    return paragraphs(segments)


def _head(p: dict, speaker: bool, times: bool, style: str) -> str:
    parts = []
    if speaker and p["speaker"] and (p["new_speaker"] or times):
        parts.append(style.format(p["speaker"]))
    if times:
        parts.append(f"[{clock(p['start'])}]")
    return " ".join(parts) + "\n" if parts else ""


def _docx(title: str, segments: list, speaker: bool, times: bool) -> bytes:
    from docx import Document
    doc = Document()
    doc.add_heading(title, level=1)
    for p in _shown(segments, speaker):
        head = _head(p, speaker, times, "{}").strip()
        paragraph = doc.add_paragraph()
        if head:
            paragraph.add_run(head).bold = True
            paragraph.add_run().add_break()
        paragraph.add_run(p["text"])
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
