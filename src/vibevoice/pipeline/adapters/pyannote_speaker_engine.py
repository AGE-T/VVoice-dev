"""VibeVoice Studio — Pyannote Speaker Engine

Real speaker diarization using Pyannote.audio 3.1.
Replaces the pass-through speaker engine with actual speaker identification.

Model: pyannote/speaker-diarization-3.1
Requires: HF token (free registration at huggingface.co)

This engine enriches TranscriptSegment objects IN-PLACE:
- Assigns speaker labels ("Speaker 0", "Speaker 1", etc.)
- Uses acoustic embeddings for stable, identity-based clustering

Known Limitations:
-----------------
Current implementation assumptions:
- Requires HuggingFace token (free, but must be set in Settings)
- Requires accepting model conditions at huggingface.co/pyannote/speaker-diarization-3.1
- Offline (batch) mode only — no streaming diarization
- No overlapping speaker refinement (overlapping speech → one speaker assigned)
- No speaker naming (labels are anonymous: "Speaker 1", "Speaker 2")
- No confidence scores for speaker assignments
- Number of speakers is auto-detected (not user-specified in v1.0)
- Falls back to pass-through ("Speaker 1" for all) if HF token is missing
  or model fails to load — this MUST be clearly communicated to the user

Expected issues:
- May split one speaker into two identities if their voice changes (tired, cold, emotional)
- May merge two speakers if their voices are very similar (same gender, similar pitch)
- Accuracy decreases with heavy background noise
- Short speaker turns (<1s) may be assigned to the wrong speaker
- Rapid speaker switching (<0.5s between turns) may cause misassignment
- Speaker labels are not stable across different recordings (no voice profiling)
- Performance not benchmarked yet
- Not validated on Hungarian meeting recordings
- VRAM usage increases with recording length (embedding cache grows)

IMPORTANT: When the Pyannote engine falls back to pass-through mode,
the UI MUST display a clear warning that diarization is NOT active
and all segments will show "Speaker 1" regardless of actual speakers.

v2.0 planned improvements:
- Streaming diarization (Diart)
- Speaker tracking with identity persistence across recordings
- Overlapping speaker separation
- User-specified number of speakers
- Confidence scores per segment
- Speaker naming (user assigns names after diarization)
"""
from __future__ import annotations

import logging
import threading
import warnings
from collections import Counter
from typing import Optional
import numpy as np

from ..types import TranscriptSegment, EngineInfo, CancelToken
from ..engines import SpeakerEngine, EngineLoadError, EngineRuntimeError, ModelMissingError

logger = logging.getLogger(__name__)


class PyannoteSpeakerEngine(SpeakerEngine):
    """Pyannote.audio 3.1 speaker diarization.

    Assigns speaker labels to transcript segments based on acoustic embeddings.
    Enriches TranscriptSegment objects IN-PLACE (no copies).
    """

    MODEL_ID = "pyannote/speaker-diarization-3.1"

    def __init__(
        self,
        hf_token: Optional[str] = None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ):
        self._hf_token = hf_token
        self._num_speakers = num_speakers  # None = auto-detect
        self._min_speakers = min_speakers  # None = no lower bound
        self._max_speakers = max_speakers  # None = no upper bound
        self._pipeline = None
        self._run_lock = threading.Lock()
        self._device = None
        self._initialized = False

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Pyannote 3.1",
            version="3.1",
            device=self._device or "cuda",
            supports_batch=True,
            supports_streaming=False,  # v2.0: Diart for streaming
            supports_hungarian=True,  # Language-agnostic (acoustic embeddings)
        )

    def initialize(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise EngineLoadError(f"PyTorch not installed: {e}")

        # Check pyannote.audio
        # NOTE: pyannote.audio 3.1+ imports torchcodec which emits a long
        # UserWarning when FFmpeg DLLs are missing on Windows. We don't use
        # torchcodec (we pre-load audio with librosa and pass in-memory
        # waveforms), so this warning is pure noise. Suppress it.
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*torchcodec.*",
                    category=UserWarning,
                )
                import pyannote.audio  # noqa: F401
        except ImportError:
            raise EngineLoadError(
                "pyannote.audio is not installed.\n"
                "Run: pip install pyannote.audio"
            )

        self._initialized = True

    def load(self) -> None:
        if self._pipeline is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            import torch
            from pyannote.audio import Pipeline  # type: ignore
            from ...utils.gpu import get_device

            device = get_device()
            logger.info("Pyannote: using device=%s", device)

            # Get HF token — check all sources
            token = self._hf_token or self._get_hf_token()
            if not token:
                raise ModelMissingError(
                    "HuggingFace token not found.\n\n"
                    "You set a token in Settings, but it was not found by the engine.\n"
                    "Possible causes:\n"
                    "1. The token was not saved properly — go to Settings → Storage → HuggingFace Token\n"
                    "2. You need to restart the app after saving the token\n"
                    "3. The token file is not readable\n\n"
                    "Also make sure you accepted the model conditions at:\n"
                    "huggingface.co/pyannote/speaker-diarization-3.1"
                )
            logger.info("Pyannote: HF token found (len=%d)", len(token))

            # Load the pipeline. Suppress the torchcodec import warning
            # (we never use file-based decoding — we always pass in-memory
            # waveforms, so torchcodec is irrelevant for us).
            #
            # NOTE on the token kwarg:
            #   pyannote.audio < 3.3   → use_auth_token=...
            #   pyannote.audio >= 3.3  → token=...  (use_auth_token removed)
            # We try `token=` first (newer API), then fall back to
            # `use_auth_token=` (older API) so we work with both versions.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*torchcodec.*",
                    category=UserWarning,
                )
                try:
                    self._pipeline = Pipeline.from_pretrained(
                        self.MODEL_ID,
                        token=token,
                    )
                except TypeError as te:
                    if "unexpected keyword argument" in str(te) and "token" in str(te):
                        # Older pyannote — use the legacy kwarg name
                        logger.info(
                            "Pyannote: token= kwarg rejected, retrying with "
                            "use_auth_token= (older pyannote.audio API)"
                        )
                        self._pipeline = Pipeline.from_pretrained(
                            self.MODEL_ID,
                            use_auth_token=token,
                        )
                    else:
                        raise
            logger.info("Pyannote: pipeline loaded from_pretrained OK")

            # Move to GPU
            self._pipeline.to(torch.device(device))
            self._device = device
            logger.info("Pyannote: pipeline moved to %s", device)

        except ModelMissingError:
            raise
        except ImportError as e:
            raise EngineLoadError(
                f"pyannote.audio not installed: {e}\n"
                f"Run: pip install pyannote.audio"
            )
        except Exception as e:
            # Log the FULL traceback so we can see the real cause instead of
            # a generic "Failed to load Pyannote" message.
            logger.exception("Pyannote load failed")
            raise EngineLoadError(f"Failed to load Pyannote: {e}")

    def unload(self) -> None:
        import gc, torch
        self._pipeline = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_ready(self) -> bool:
        return self._pipeline is not None

    def diarize(self, segments: list[TranscriptSegment],
                audio: np.ndarray, sample_rate: int,
                cancel: Optional[CancelToken] = None) -> None:
        """Assign speaker labels to segments using Pyannote.

        Modifies segments IN-PLACE: updates the speaker field.
        """
        if not self.is_ready():
            raise EngineRuntimeError("Pyannote not loaded. Call load() first.")

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        if not segments:
            return

        try:
            import torch

            # Ensure audio is float32 at 16kHz
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            if sample_rate != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000

            # Convert numpy waveform → torch.Tensor of shape (channel, time).
            # pyannote.audio 3.1 canonical input is a torch.Tensor; passing a
            # raw numpy array works in some versions but raises TypeError in
            # others. Converting explicitly is the safe path.
            waveform_tensor = torch.from_numpy(audio).float()
            if waveform_tensor.ndim == 1:
                # (time,) → (1, time)  — single channel
                waveform_tensor = waveform_tensor.unsqueeze(0)
            # Move to the same device as the pipeline
            if self._device:
                waveform_tensor = waveform_tensor.to(self._device)

            # Run Pyannote diarization
            # Run Pyannote diarization with configurable speaker bounds.
            # min_speakers / max_speakers help when the auto-detect misses
            # speakers (e.g. 3 speakers detected as 2).
            diarization_params = {}
            if self._num_speakers:
                diarization_params["num_speakers"] = self._num_speakers
            else:
                # Use bounds if provided (more flexible than exact num_speakers)
                if self._min_speakers:
                    diarization_params["min_speakers"] = self._min_speakers
                if self._max_speakers:
                    diarization_params["max_speakers"] = self._max_speakers

            if diarization_params:
                logger.info("Pyannote: diarization params: %s", diarization_params)

            with self._run_lock:
                diarization = self._pipeline(
                    {"waveform": waveform_tensor, "sample_rate": sample_rate},
                    **diarization_params,
                )

            # Log the actual return type so we can diagnose version differences
            logger.info(
                "Pyannote: pipeline returned type=%s, module=%s",
                type(diarization).__name__,
                type(diarization).__module__,
            )

            # Convert the diarization result to a list of (turn, _, speaker) tuples.
            # Pyannote 3.1 (per HF docs) returns an Annotation object with itertracks().
            # Some newer pyannote versions return a DiarizeOutput object instead.
            # We handle all cases robustly:
            raw_tracks = []

            if hasattr(diarization, "itertracks"):
                # Classic pyannote.audio Annotation object (per HF docs)
                raw_tracks = list(diarization.itertracks(yield_label=True))

            elif hasattr(diarization, "speaker_diarization"):
                # Newer pyannote - DiarizeOutput.speaker_diarization is the Annotation
                logger.info("Pyannote: accessing DiarizeOutput.speaker_diarization")
                annotation = diarization.speaker_diarization
                if hasattr(annotation, "itertracks"):
                    raw_tracks = list(annotation.itertracks(yield_label=True))
                else:
                    logger.warning(
                        "Pyannote: speaker_diarization is %s, has no itertracks",
                        type(annotation).__name__,
                    )

            elif hasattr(diarization, "to_annotation"):
                # Some versions have a conversion method
                logger.info("Pyannote: converting via to_annotation()")
                annotation = diarization.to_annotation()
                raw_tracks = list(annotation.itertracks(yield_label=True))

            elif hasattr(diarization, "annotation"):
                # Some wrappers expose .annotation as a property/method
                logger.info("Pyannote: accessing .annotation property")
                annotation = diarization.annotation
                if hasattr(annotation, "itertracks"):
                    raw_tracks = list(annotation.itertracks(yield_label=True))

            elif isinstance(diarization, dict):
                # Dict-style output (some experimental versions)
                logger.info("Pyannote: dict-style output, keys=%s", list(diarization.keys()))
                for key in ("speaker_diarization", "annotation", "tracks", "segments"):
                    if key in diarization and hasattr(diarization[key], "itertracks"):
                        raw_tracks = list(diarization[key].itertracks(yield_label=True))
                        break

            if not raw_tracks:
                # Last resort: introspect the object for any iterable of tracks
                logger.warning(
                    "Pyannote: could not extract tracks from %s. "
                    "Available attributes: %s",
                    type(diarization).__name__,
                    [a for a in dir(diarization) if not a.startswith("_")][:20],
                )

            logger.info("Pyannote: diarization produced %d tracks", len(raw_tracks))

            # Build a list of speaker turns from the diarization result
            speaker_turns = []
            for turn, _, speaker in raw_tracks:
                speaker_turns.append({
                    "start": turn.start,
                    "end": turn.end,
                    "speaker": speaker,  # e.g. "SPEAKER_00"
                })

            # Log unique speakers for debugging
            unique_speakers = sorted(set(t["speaker"] for t in speaker_turns))
            logger.info(
                "Pyannote: %d unique speakers detected: %s",
                len(unique_speakers), unique_speakers,
            )
            # Also print to console so the user can see it without log config
            print(
                f"[Pyannote] {len(speaker_turns)} tracks, "
                f"{len(unique_speakers)} speakers: {unique_speakers}",
                flush=True,
            )

            if not speaker_turns:
                # No speakers detected — assign default
                logger.warning("Pyannote: no speaker tracks detected, using default Speaker 1")
                for seg in segments:
                    if seg.speaker is None:
                        seg.speaker = "Speaker 1"
                return

            # Assign speaker to each transcript segment.
            #
            # M2 Conversation Builder — WORD-LEVEL speaker assignment.
            #
            # For each segment, for each WORD in segment.words:
            #   1. Find the speaker turn whose [start, end] CONTAINS the word's
            #      midpoint (word["start"] + word["end"]) / 2.0.
            #   2. If no turn contains the midpoint, find the turn with MAX
            #      OVERLAP with [word["start"], word["end"]].
            #   3. If still no match (no turns at all — shouldn't happen here
            #      because we early-returned above), use the nearest turn by
            #      start time.
            #   4. Add a "speaker" key to the word dict. NEVER modify the
            #      word's text/start/end/confidence — only ADD the speaker.
            #
            # The SEGMENT's speaker is derived from its words: MAJORITY speaker
            # (most common among the segment's words). Ties → first word's
            # speaker (deterministic). Segments with NO words fall back to the
            # existing segment-level overlap/midpoint matching.
            #
            # M2 rules:
            #   - NEVER modify word text, start, end, or confidence.
            #   - NEVER reorder words or segments.
            #   - DETERMINISTIC (same input → same output).
            #   - Words without a matching turn get the nearest speaker
            #     (never None if turns exist).

            def _humanize(label: str) -> str:
                """Convert 'SPEAKER_00' → 'Speaker 1' (human-friendly, 1-indexed)."""
                try:
                    speaker_num = label.replace("SPEAKER_", "")
                    return f"Speaker {int(speaker_num) + 1}"
                except (ValueError, AttributeError):
                    # Already humanized or unknown format — return as-is.
                    return label

            def _speaker_for_word(w_start: float, w_end: float) -> Optional[str]:
                """Find the best speaker turn for a [start, end] word interval.

                Deterministic order: midpoint containment → max overlap →
                nearest by start time. Returns the raw 'SPEAKER_XX' label
                (call _humanize() to convert). Returns None only if
                speaker_turns is empty (shouldn't happen here).
                """
                w_mid = (w_start + w_end) / 2.0

                # 1. Containment: turn whose [start, end] contains the midpoint.
                for turn in speaker_turns:
                    if turn["start"] <= w_mid <= turn["end"]:
                        return turn["speaker"]

                # 2. Max overlap with [w_start, w_end].
                best_speaker = None
                best_overlap = 0.0
                for turn in speaker_turns:
                    overlap_start = max(w_start, turn["start"])
                    overlap_end = min(w_end, turn["end"])
                    overlap = max(0.0, overlap_end - overlap_start)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_speaker = turn["speaker"]
                if best_speaker is not None:
                    return best_speaker

                # 3. Nearest turn by start time. Iteration order is stable
                #    (speaker_turns is built in pyannote output order), so
                #    ties are broken deterministically.
                nearest_turn = None
                nearest_dist = None
                for turn in speaker_turns:
                    dist = abs(turn["start"] - w_mid)
                    if nearest_dist is None or dist < nearest_dist:
                        nearest_dist = dist
                        nearest_turn = turn
                return nearest_turn["speaker"] if nearest_turn else None

            for seg in segments:
                if cancel and cancel.is_cancelled:
                    raise RuntimeError("Cancelled")

                if seg.words:
                    # Assign speaker to each word in this segment.
                    word_speakers: list[str] = []
                    for w in seg.words:
                        raw = _speaker_for_word(
                            float(w.get("start", 0.0)),
                            float(w.get("end", 0.0)),
                        )
                        if raw is None:
                            # No turns at all — defensive only (early-return
                            # above guards this). Skip this word.
                            continue
                        # ONLY add the speaker key — never touch
                        # text/start/end/confidence.
                        w["speaker"] = _humanize(raw)
                        word_speakers.append(w["speaker"])

                    if word_speakers:
                        # Majority speaker. Counter is a dict subclass, so
                        # keys iterate in insertion order (first occurrence
                        # first). With a tie, the first speaker inserted has
                        # the max count and is returned — which is the first
                        # word's speaker (deterministic per M2 rules).
                        counts = Counter(word_speakers)
                        max_count = max(counts.values())
                        majority = next(
                            sp for sp, c in counts.items() if c == max_count
                        )
                        seg.speaker = majority
                        continue

                # Fallback: segment has no words (or no word speakers derived).
                # Use the existing segment-level overlap/midpoint matching.
                seg_mid = (seg.start + seg.end) / 2.0
                best_speaker = None
                best_overlap = 0.0

                for turn in speaker_turns:
                    # Calculate overlap between segment and speaker turn
                    overlap_start = max(seg.start, turn["start"])
                    overlap_end = min(seg.end, turn["end"])
                    overlap = max(0.0, overlap_end - overlap_start)

                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_speaker = turn["speaker"]

                # Also try midpoint matching as fallback
                if best_speaker is None:
                    for turn in speaker_turns:
                        if turn["start"] <= seg_mid <= turn["end"]:
                            best_speaker = turn["speaker"]
                            break

                if best_speaker is None:
                    best_speaker = speaker_turns[0]["speaker"]

                seg.speaker = _humanize(best_speaker)

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Pyannote diarization failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"Pyannote diarization failed: {e}")

    @staticmethod
    def _get_hf_token() -> Optional[str]:
        """Get HF token from multiple sources (with detailed logging):
        1. Environment variable (HF_TOKEN, HUGGING_FACE_HUB_TOKEN)
        2. hf_token.txt file (written by Settings page)
        3. app_settings.json (written by Settings page)

        Logs every source checked so the user can see EXACTLY why the token
        is (or isn't) being found.
        """
        import os
        import json
        from pathlib import Path

        # 1. Check environment variable
        env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if env_token:
            logger.info(
                "Pyannote token: FOUND in environment variable (len=%d)",
                len(env_token),
            )
            return env_token
        logger.info(
            "Pyannote token: NOT in env vars (HF_TOKEN=%s, HUGGING_FACE_HUB_TOKEN=%s)",
            os.environ.get("HF_TOKEN"), os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        )

        # Resolve config directory — log the actual path so the user can verify
        appdata = os.environ.get("APPDATA", str(Path.home()))
        config_dir = Path(appdata) / "VibeVoiceStudio"
        logger.info("Pyannote token: config dir resolved to %s", config_dir)
        logger.info("Pyannote token: APPDATA env = %s", appdata)

        if not config_dir.exists():
            logger.warning(
                "Pyannote token: config dir does NOT exist — Settings page never ran, "
                "or APPDATA is misconfigured. This is why no token was found."
            )
            return None

        # 2. Check hf_token.txt file
        token_file = config_dir / "hf_token.txt"
        if token_file.exists():
            try:
                raw = token_file.read_text(encoding="utf-8")
                token = raw.strip()
                if token:
                    logger.info(
                        "Pyannote token: FOUND in %s (len=%d)",
                        token_file, len(token),
                    )
                    return token
                logger.warning(
                    "Pyannote token: %s exists but is EMPTY — token was cleared in Settings",
                    token_file,
                )
            except Exception as exc:
                logger.warning("Pyannote token: failed to read %s: %s", token_file, exc)
        else:
            logger.info("Pyannote token: %s does NOT exist", token_file)

        # 3. Check app_settings.json
        settings_file = config_dir / "app_settings.json"
        if settings_file.exists():
            try:
                data = json.loads(settings_file.read_text(encoding="utf-8"))
                token = data.get("hf_token", "")
                if token:
                    logger.info(
                        "Pyannote token: FOUND in %s (len=%d)",
                        settings_file, len(token),
                    )
                    return token
                logger.info(
                    "Pyannote token: %s exists but has no 'hf_token' key "
                    "(or value is empty). Keys present: %s",
                    settings_file, list(data.keys()),
                )
            except Exception as exc:
                logger.warning(
                    "Pyannote token: failed to parse %s: %s", settings_file, exc
                )
        else:
            logger.info("Pyannote token: %s does NOT exist", settings_file)

        logger.warning(
            "Pyannote token: NOT FOUND in any source. To fix:\n"
            "  1. Open Settings → HuggingFace Token\n"
            "  2. Paste your token (starts with hf_...)\n"
            "  3. Press Tab or click outside the field (triggers save)\n"
            "  4. RESTART the app (engine reads token at startup)\n"
            "  Expected token file: %s",
            token_file,
        )
        return None

