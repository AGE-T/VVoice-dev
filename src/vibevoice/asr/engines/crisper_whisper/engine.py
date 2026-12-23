"""VibeVoice Studio — CrisperWhisper ASR Engine

CrisperWhisper 2.0 backend. Implements the AsrEngine interface using the
crisperwhisper Python package (transformers backend for Windows compatibility).

Key features:
- Verbatim / intended transcription modes
- Supervised cross-attention word timestamps (~30ms boundary error)
- Conditional continuation longform (no chunk-boundary artifacts)
- Built-in hallucination mitigation (n-gram loop detection + repair)
- Language auto-detection

The engine passes numpy arrays directly to CrisperWhisper's transcribe()
(which accepts Union[str, Path, np.ndarray]). No temp WAV file needed.

V2.3 (CrisperWhisper-Engine): added as the second first-class ASR engine in
the registry. The `crisperwhisper` package is imported lazily inside
initialize()/load() so this module imports cleanly even when the package is
not installed — registration always succeeds, initialize() raises a clear
EngineLoadError when the user tries to use it.
"""
from __future__ import annotations

import logging
from typing import Optional
import numpy as np

from ...pipeline_types_bridge import (
    EngineCapabilities, EngineInfo, TranscriptSegment, AsrOptions, CancelToken,
)
from ....pipeline.engines import AsrEngine, EngineLoadError, EngineRuntimeError
from .capabilities import CRISPER_WHISPER_CAPABILITIES
from .config import CrisperWhisperConfig
from .runtime import select_backend, is_crisperwhisper_installed

logger = logging.getLogger(__name__)


class CrisperWhisperAsrEngine(AsrEngine):
    """CrisperWhisper 2.0 ASR engine.

    Uses the crisperwhisper package with the transformers backend (Windows-
    compatible). On Linux with the ct2 fork installed, the ct2 backend can be
    used for faster inference + speculative decoding.

    Model size (Issue 4 — Fix-CW-Speakers-UI-Quality): the UI exposes a
    "Model size" dropdown (Large / Turbo / Medium / Small) when this engine
    is selected. The PipelineWorker passes the chosen size through
    EnginePool.get_asr(model_size=...) which calls set_model_size() on the
    freshly-constructed engine BEFORE load(). Switching sizes invalidates
    the cached model — the pool uses a size-aware cache key so different
    sizes don't collide.
    """

    __engine_id__ = "crisper_whisper"

    MODEL_ID = "nyralabs/CrisperWhisper2.0_large"

    # V2.4 (Issue 4 — Fix-CW-Speakers-UI-Quality): the four public CrisperWhisper
    # 2.0 model variants. The UI's "Model size" dropdown maps each label to one
    # of these HF repo IDs. Larger = better quality, slower; smaller = faster,
    # lower quality. The default ("large") matches the original hardcoded MODEL_ID
    # so existing callers that never set a size get the same behavior.
    MODEL_SIZES = {
        "large": "nyralabs/CrisperWhisper2.0_large",
        "turbo": "nyralabs/CrisperWhisper2.0_turbo",
        "medium": "nyralabs/CrisperWhisper2.0_medium",
        "small": "nyralabs/CrisperWhisper2.0_small",
    }

    def __init__(self, model_id: str = MODEL_ID, config: Optional[CrisperWhisperConfig] = None):
        self._model_size = "large"
        self._model_id = model_id or self.MODEL_SIZES["large"]
        self._config = config or CrisperWhisperConfig()
        self._model = None
        self._device = None
        self._backend = None
        self._initialized = False

    def set_model_size(self, size: str) -> None:
        """Set the CrisperWhisper model size BEFORE load().

        Maps a size label ("large" / "turbo" / "medium" / "small") to its
        HuggingFace repo ID and stores both on the engine. Called by the
        EnginePool after construction (the UI passes the size through the
        PipelineWorker → engine_pool.get_asr(model_size=...)). MUST be called
        before load() — changing the size after load() has no effect until the
        engine is re-loaded.

        Unknown sizes fall back to "large" (the default) with a warning log.
        """
        if size not in self.MODEL_SIZES:
            logger.warning(
                "CrisperWhisper: unknown model size %r — falling back to 'large'. "
                "Valid sizes: %s", size, list(self.MODEL_SIZES.keys()),
            )
            size = "large"
        self._model_size = size
        self._model_id = self.MODEL_SIZES[size]
        logger.info("CrisperWhisper: model size set to %s (%s)", size, self._model_id)

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="CrisperWhisper 2.0 Large",
            version="2.0",
            device=self._device or "cuda",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,  # based on Whisper, supports Hungarian
            capabilities=CRISPER_WHISPER_CAPABILITIES,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return CRISPER_WHISPER_CAPABILITIES

    def initialize(self) -> None:
        """Validate that crisperwhisper is installed and select the backend."""
        if not is_crisperwhisper_installed():
            raise EngineLoadError(
                "crisperwhisper is not installed.\n"
                "Install with: pip install crisperwhisper[transformers]\n"
                "(Use [ct2] on Linux for faster inference + speculative decoding)"
            )

        # Select the backend (auto → transformers on Windows, ct2 on Linux)
        self._backend = select_backend(self._config.backend)
        logger.info("CrisperWhisper: using backend=%s", self._backend)

        # Check torch (required by both backends)
        try:
            import torch  # noqa: F401
        except ImportError as e:
            raise EngineLoadError(f"PyTorch not installed: {e}")

        self._initialized = True

    def load(self) -> None:
        """Load the CrisperWhisper model into memory.

        API reference (from crisperwhisper/model.py):
            CrisperWhisperModel(
                model_name_or_path: str,
                backend: str = "auto",        # "auto", "ct2", "transformers"
                compute_type: str = "float16", # passed to the CONSTRUCTOR, not transcribe()
                device: str = "auto",          # "auto", "cuda", "cpu"
                ...
            )
        """
        if self._model is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            import torch
            from crisperwhisper import CrisperWhisperModel

            # Select device — "auto" lets CrisperWhisper pick (cuda if available)
            device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(
                "CrisperWhisper: loading model %s (backend=%s, device=%s, compute_type=%s)",
                self._model_id, self._backend, device, self._config.compute_type,
            )

            # Construct the model. compute_type and device go to the CONSTRUCTOR
            # (NOT to transcribe() — that's a common mistake).
            self._model = CrisperWhisperModel(
                self._model_id,
                backend=self._backend,
                compute_type=self._config.compute_type,
                device=device,
            )
            self._device = device

            logger.info("CrisperWhisper: model loaded on %s", device)

        except EngineLoadError:
            raise
        except Exception as e:
            logger.exception("CrisperWhisper load failed")
            raise EngineLoadError(f"Failed to load CrisperWhisper: {e}")

    def unload(self) -> None:
        """Free model memory."""
        import gc
        self._model = None
        self._device = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def is_ready(self) -> bool:
        return self._model is not None

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        options: AsrOptions,
        cancel: Optional[CancelToken] = None,
    ) -> list[TranscriptSegment]:
        """Transcribe audio using CrisperWhisper.

        Returns TranscriptSegments with:
          - text, start, end from result.chunks (or the full text if no chunks)
          - words: list of {text, start, end} from result.words
          - language: from result.language
          - confidence: None (CrisperWhisper doesn't expose per-segment confidence)
        """
        if not self.is_ready():
            raise EngineRuntimeError(
                "CrisperWhisper engine not loaded. Call load() first."
            )

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        # CrisperWhisper expects float32 mono audio at 16kHz
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.flatten()

        # Resample to 16kHz if needed
        if sample_rate != 16000:
            try:
                import librosa
                audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
                sample_rate = 16000
            except Exception as e:
                logger.warning("CrisperWhisper: resample failed (%s), using original SR", e)

        audio_duration = len(audio) / sample_rate

        # CRisperWhisper's transcribe() accepts numpy arrays directly:
        #   audio: Union[str, Path, np.ndarray]
        # No temp WAV file needed — pass the numpy array + sample rate.
        try:
            logger.info(
                "CrisperWhisper: transcribing %.1fs audio (mode=%s, word_ts=%s, backend=%s)",
                audio_duration,
                self._config.mode,
                self._config.word_timestamps,
                self._backend,
            )

            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

            # Build transcribe kwargs from config + AsrOptions.
            # API reference (from crisperwhisper/model.py transcribe signature):
            #   transcribe(audio, *, language, mode, hotwords, sr, longform_strategy,
            #              chunk_duration, stride, context_words, drop_words,
            #              timestamp_aware_drop, temperature_fallback, max_new_tokens,
            #              speculative_decoding, speculative_mode,
            #              hallucination_mitigation, early_eot_recovery,
            #              word_timestamps, alignment_heads, suppress_tokens)
            #
            # NOTE: compute_type is NOT a transcribe() parameter — it goes to
            # the constructor (handled in load()). Passing it here raises
            # TypeError: unexpected keyword argument 'compute_type'.
            mode = getattr(options, "crisperwhisper_mode", None) or self._config.mode

            transcribe_kwargs = {
                "language": options.language if options.language and options.language != "auto" else "en",
                "mode": mode,
                "word_timestamps": self._config.word_timestamps,
                "hallucination_mitigation": self._config.hallucination_mitigation,
                "longform_strategy": self._config.longform_strategy,
                "temperature_fallback": self._config.temperature_fallback,
                "early_eot_recovery": self._config.early_eot_recovery,
                "sr": sample_rate,  # sample rate for the numpy array
            }

            # speculative_decoding is ct2-only. On the transformers backend
            # it's ignored (with a warning), so only pass it if ct2 is active.
            if self._backend == "ct2" and self._config.speculative_decoding:
                transcribe_kwargs["speculative_decoding"] = True

            # Hotwords (Pro models only — passing to standard models degrades
            # quality). The CrisperWhisper docs explicitly warn:
            #   "Do not pass hotwords to the standard models: they were never
            #    trained with hotword prompts, so it can degrade transcription;
            #    the package raises a UserWarning if you do."
            # Pro model IDs contain "_pro" (e.g. nyralabs/CrisperWhisper2.0_large_pro);
            # standard model IDs do not (e.g. nyralabs/CrisperWhisper2.0_large).
            if options.hotwords:
                model_id_lower = self._model_id.lower()
                if "_pro" in model_id_lower or "pro" in model_id_lower:
                    transcribe_kwargs["hotwords"] = [
                        w.strip() for w in options.hotwords.replace("\n", ",").split(",") if w.strip()
                    ]
                else:
                    logger.info(
                        "CrisperWhisper: hotwords ignored — standard models (non-Pro) "
                        "were not trained with hotword prompts and passing them degrades "
                        "quality. Use a Pro model for hotword support."
                    )

            logger.info("CrisperWhisper: transcribe kwargs=%s", list(transcribe_kwargs.keys()))

            # Call transcribe() with the numpy array directly (no temp file).
            # The API accepts: audio: Union[str, Path, np.ndarray]
            result = self._model.transcribe(audio, **transcribe_kwargs)

            # Convert result to TranscriptSegments
            segments: list[TranscriptSegment] = []

            # If we have chunks (longform), use them; otherwise create one
            # segment. NOTE: CrisperWhisper's result.chunks often DON'T have
            # start/end timestamps populated (they're only emitted in longform
            # mode with continuation). When chunks lack timestamps, every
            # segment would otherwise land at [0.0, 1.0] (the per-chunk fallback
            # below) — and when Pyannote runs diarization it matches segments
            # to speaker turns by time overlap, so all segments at [0.0, 1.0]
            # get attributed to the SAME speaker (the one whose turn overlaps
            # that range). The fix: detect whether chunks carry real
            # timestamps; if not, distribute the segments proportionally across
            # the audio duration based on each chunk's text length. This gives
            # each segment a distinct time range so Pyannote can match them to
            # different speaker turns. (Issue 1 — Fix-CW-Speakers-UI-Quality.)
            chunks = getattr(result, "chunks", None)
            if chunks:
                # Detect whether any chunk carries a real timestamp. Both
                # start and end are checked — some variants populate only end.
                has_timestamps = any(
                    float(getattr(c, "start", 0.0) or 0.0) > 0
                    or float(getattr(c, "end", 0.0) or 0.0) > 0
                    for c in chunks
                )

                if has_timestamps:
                    # Chunks have real timestamps — use them directly. Fall
                    # back to start + 1.0s if a chunk's end is missing/zero
                    # or end < start (CrisperWhisper can return chunks where
                    # `end` is None or 0.0, especially for the last chunk).
                    for chunk in chunks:
                        text = (getattr(chunk, "text", "") or "").strip()
                        if not text:
                            continue
                        start = float(getattr(chunk, "start", 0.0) or 0.0)
                        end = float(getattr(chunk, "end", 0.0) or 0.0)
                        if end <= 0.0 or end < start:
                            end = start + 1.0  # 1-second fallback
                        segments.append(TranscriptSegment(
                            text=text,
                            start=start,
                            end=end,
                            language=getattr(result, "language", None),
                            confidence=None,
                        ))
                else:
                    # Chunks DON'T have timestamps — distribute proportionally
                    # across the audio duration based on text length. This is
                    # CRITICAL for Pyannote speaker attribution: without
                    # distributed timestamps, all segments overlap at
                    # [0.0, 1.0] and Pyannote assigns them all to the same
                    # speaker turn. By spreading them across the full audio
                    # duration (each segment gets a share proportional to its
                    # text length), Pyannote can match each segment to a
                    # different speaker turn.
                    total_chars = sum(
                        len((getattr(c, "text", "") or "").strip())
                        for c in chunks
                    )
                    if total_chars <= 0:
                        total_chars = 1
                    # Use the real audio duration when available; fall back to
                    # 1.0s per segment when audio_duration is unknown so the
                    # segments still get distinct, monotonically-increasing
                    # time ranges (better than all-zero).
                    use_duration = audio_duration if audio_duration > 0 else (
                        float(len([c for c in chunks if (getattr(c, "text", "") or "").strip()])) * 1.0
                    )
                    current_time = 0.0
                    for chunk in chunks:
                        text = (getattr(chunk, "text", "") or "").strip()
                        if not text:
                            continue
                        seg_duration = (len(text) / total_chars) * use_duration
                        start = current_time
                        end = current_time + seg_duration
                        segments.append(TranscriptSegment(
                            text=text,
                            start=start,
                            end=end,
                            language=getattr(result, "language", None),
                            confidence=None,
                        ))
                        current_time = end
            else:
                # Single segment (short audio)
                text = (getattr(result, "text", "") or "").strip()
                if text:
                    segments.append(TranscriptSegment(
                        text=text,
                        start=0.0,
                        # Use audio_duration if available, else 1.0s fallback.
                        # Without a valid end, _distribute_words can't assign
                        # any words to this segment.
                        end=audio_duration if audio_duration > 0 else 1.0,
                        language=getattr(result, "language", None),
                        confidence=None,
                    ))

            # If word_timestamps=True, populate the words list on each segment.
            # CrisperWhisper returns a flat result.words list (not per-chunk).
            # We need to distribute words across segments by time range.
            words = getattr(result, "words", None)
            if words and segments:
                self._distribute_words(segments, words)
            elif not words and self._config.word_timestamps:
                # Warn if the user requested word timestamps but the model
                # didn't return any — helps diagnose why exports show
                # "Total words: 0". Common causes: the model variant doesn't
                # support word timestamps, or the transformers backend
                # silently dropped them.
                logger.warning(
                    "CrisperWhisper: word_timestamps=True but result.words "
                    "is empty/None — word-level timestamps will be missing "
                    "from the transcript. Check the model variant and backend."
                )

            logger.info(
                "CrisperWhisper: transcribed %d segments, %d words, language=%s",
                len(segments),
                sum(len(s.words) for s in segments),
                getattr(result, "language", None),
            )

            return segments

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"CrisperWhisper transcription failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"CrisperWhisper transcription failed: {e}")

    @staticmethod
    def _distribute_words(segments: list[TranscriptSegment], words: list) -> None:
        """Distribute a flat list of WordTimestamp objects across segments.

        CrisperWhisper returns result.words as a flat list. We assign each word
        to the segment whose [start, end] range contains the word's start time.
        
        Boundary case: if a word's start time exactly equals a segment boundary
        (e.g. word start=1.0 and seg0.end=1.0, seg1.start=1.0), the word goes
        to the LATER segment (seg1). This is the correct behavior because the
        word belongs to the content that starts at that boundary, not the
        content that ended there.
        """
        for word in words:
            w_start = float(getattr(word, "start", 0.0) or 0.0)
            w_end = float(getattr(word, "end", w_start) or w_start)
            w_text = (getattr(word, "word", "") or "").strip()

            # Find the segment containing this word.
            # Use half-open interval [start, end) so that a word at a boundary
            # goes to the later segment (not the earlier one).
            best_seg = None
            for seg in segments:
                if seg.start <= w_start < seg.end:
                    best_seg = seg
                    break
            
            # Edge case: the LAST segment's end is inclusive (the last word
            # might have start == last_seg.end). Check the last segment specially.
            if best_seg is None and segments:
                last_seg = segments[-1]
                if w_start == last_seg.end:
                    best_seg = last_seg

            # If no exact match, find the nearest segment
            if best_seg is None:
                min_dist = float("inf")
                for seg in segments:
                    dist = min(abs(w_start - seg.start), abs(w_start - seg.end))
                    if dist < min_dist:
                        min_dist = dist
                        best_seg = seg

            if best_seg is not None:
                best_seg.words.append({
                    "text": w_text,
                    "start": w_start,
                    "end": w_end,
                    "confidence": None,  # CrisperWhisper doesn't expose per-word confidence
                })
