"""
VibeVoice Studio — FFmpeg Detection & Audio Extraction
"""
from __future__ import annotations
import os, shutil, subprocess, tempfile
from pathlib import Path
from typing import Optional

SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".aac", ".m4a", ".opus"}
SUPPORTED_VIDEO_FORMATS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".flv"}
ALL_SUPPORTED_FORMATS = SUPPORTED_AUDIO_FORMATS | SUPPORTED_VIDEO_FORMATS


def find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")

def find_ffprobe() -> Optional[str]:
    return shutil.which("ffprobe")

def is_ffmpeg_available() -> bool:
    return find_ffmpeg() is not None

def get_ffmpeg_version() -> Optional[str]:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    try:
        result = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return result.stdout.split("\n")[0].replace("ffmpeg version", "").strip().split()[0]
    except Exception:
        pass
    return None

def is_video_file(path: str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_VIDEO_FORMATS

def is_supported_file(path: str) -> bool:
    return Path(path).suffix.lower() in ALL_SUPPORTED_FORMATS

def extract_audio_from_video(video_path: str, output_path: Optional[str] = None, on_progress=None) -> str:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is not installed. Video files require FFmpeg for audio extraction.\n"
            "Install: winget install Gyan.FFmpeg"
        )
    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".wav", prefix="vv_extract_")
        os.close(fd)
    try:
        cmd = [ffmpeg, "-i", video_path, "-vn", "-acodec", "pcm_s16le",
               "-ar", "16000", "-ac", "1", "-y", output_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg extraction failed:\n{result.stderr[-500:]}")
        return output_path
    except subprocess.TimeoutExpired:
        raise RuntimeError("FFmpeg extraction timed out.")
    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(f"FFmpeg extraction failed: {e}")

def get_media_duration(path: str) -> Optional[float]:
    ffprobe = find_ffprobe()
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return float(result.stdout.strip())
    except Exception:
        pass
    return None
