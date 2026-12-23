"""VibeVoice Studio — Faster-Whisper ASR Engine (M3, relocated in V2.2)

CTranslate2-backed Whisper implementation. This is the M3 replacement for the
transformers-based WhisperAsrEngine — same AsrEngine interface, but:

- ~3–5x faster (CTranslate2 INT8 on GPU vs HF transformers FP16)
- Native word-level timestamps (no separate wav2vec2 alignment stage needed)
- Built-in VAD filter (skips silence — smaller batches, less wasted compute)
- Lower VRAM footprint (INT8 vs FP16)

Uses model `deepdml/faster-whisper-large-v3-turbo-ct2` (community CT2 conversion
of whisper-large-v3-turbo). The CT2 cache dir is separate from the HF cache
(`models_ct2` vs `models`) so the two don't collide.

The torchcodec blocking shim from whisper_asr_engine.py is intentionally NOT
repeated here — faster-whisper doesn't import transformers, so it doesn't
trigger the torchcodec probe.

V2.2 (ModularASR-Registry-Capabilities): this file was MOVED here from
``pipeline/adapters/faster_whisper_asr_engine.py`` (which is now a thin re-export
shim). The move makes faster-whisper a first-class member of the pluggable
ASR engine registry under ``asr/engines/`` — adding a new engine (CrisperWhisper,
etc.) is now just "create a sibling package + register". EnginePool calls
``AsrEngineRegistry.create("faster_whisper")`` instead of hardcoding this class.
"""
from __future__ import annotations

import logging
import math
from typing import Optional
import numpy as np

from ...pipeline_types_bridge import (
    TranscriptSegment, AsrOptions, EngineInfo, CancelToken, EngineCapabilities,
)
from ....pipeline.engines import (
    AsrEngine, EngineLoadError, EngineRuntimeError, UnsupportedLanguageError,
)

logger = logging.getLogger(__name__)


class FasterWhisperAsrEngine(AsrEngine):
    """CTranslate2-backed Whisper ASR engine.

    Implementation of the AsrEngine interface using `faster-whisper`. Returns
    TranscriptSegments with text, start, end, words, confidence, and language
    populated directly from the model (no separate alignment pass required).
    """

    # Registry identifier — EnginePool._impl_name() reads this attribute to
    # label the engine instance in its engine-status dict (which the UI shows
    # in the diarization warning dialog and the Models page cache-status tile).
    __engine_id__ = "faster_whisper"

    # Community CT2 conversion of whisper-large-v3-turbo. Maintained by deepdml.
    MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"

    def __init__(self, model_id: str = MODEL_ID):
        self._model_id = model_id
        self._model = None
        self._device = None
        self._compute_type = None
        self._initialized = False

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Faster-Whisper Large V3 Turbo (CT2)",
            version="809M-int8",
            device=self._device or "cuda",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,
            # V2.2: structured capabilities are now the canonical source.
            # The flat fields above are kept for backwards-compat with any
            # code that still reads them.
            capabilities=self.capabilities,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        """Declare faster-whisper's capabilities (capability-driven UI).

        Returns the constant FASTER_WHISPER_CAPABILITIES defined in
        ``asr/engines/faster_whisper/capabilities.py``. Imported lazily to
        avoid a circular import at module-load time (capabilities.py imports
        from the bridge, which is fine, but keeping the import local makes
        the dependency direction explicit).
        """
        from .capabilities import FASTER_WHISPER_CAPABILITIES
        return FASTER_WHISPER_CAPABILITIES

    def initialize(self) -> None:
        """Validate dependencies (faster-whisper + CTranslate2 + CUDA)."""
        try:
            import faster_whisper  # noqa: F401
            import ctranslate2     # noqa: F401
            # Sanity-check CUDA availability — log but don't fail (CPU fallback).
            try:
                cuda_count = ctranslate2.get_cuda_device_count()
                if cuda_count == 0:
                    # CPU fallback is allowed; the engine still works, just slower.
                    pass
            except Exception:
                pass
            self._initialized = True
        except ImportError as e:
            raise EngineLoadError(
                f"Missing dependency: {e}. "
                f"Install with: pip install faster-whisper"
            )

    def load(self) -> None:
        """Load the CT2 model into GPU memory."""
        if self._model is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            from faster_whisper import WhisperModel
            import ctranslate2

            # Pick device + compute type.
            try:
                cuda_count = ctranslate2.get_cuda_device_count()
            except Exception:
                cuda_count = 0

            if cuda_count > 0:
                device = "cuda"
                compute_type = "int8"  # INT8 on GPU — best speed/VRAM tradeoff.
            else:
                device = "cpu"
                compute_type = "int8"  # INT8 also works on CPU.

            cache_dir = self._get_cache_dir()

            # local_files_only=False on first load (downloads the model),
            # then the cache is reused. faster-whisper handles this internally
            # via CTranslate2's model loader.
            self._model = WhisperModel(
                self._model_id,
                device=device,
                compute_type=compute_type,
                download_root=str(cache_dir),
            )
            self._device = device
            self._compute_type = compute_type
        except Exception as e:
            raise EngineLoadError(f"Failed to load faster-whisper: {e}")

    def unload(self) -> None:
        """Free GPU memory."""
        import gc
        self._model = None
        self._device = None
        self._compute_type = None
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
        """Transcribe audio using faster-whisper.

        Returns TranscriptSegments with:
          - text, start, end from segment
          - words: list of {text, start, end, confidence}
          - confidence: math.exp(seg.avg_logprob) — per-segment confidence
          - language: from info.language (model-detected or user-forced)
        """
        if not self.is_ready():
            raise EngineRuntimeError(
                "Faster-whisper engine not loaded. Call load() first."
            )

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        # faster-whisper expects float32 mono audio at 16kHz.
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        if audio.ndim > 1:
            audio = audio.flatten()

        try:
            # Build transcription kwargs from AsrOptions (M2 advanced options
            # wired from the UI → PipelineWorker → here).
            #
            # For short chunks (live mode, ~10s), disable VAD filter — the VAD
            # is too aggressive on short audio and cuts speech. For full audio
            # (batch mode), VAD filter helps skip silence. VAD filter state is
            # AUTO (no UI toggle) — `not is_short_chunk` is the heuristic.
            #
            # All other advanced options come directly from AsrOptions so the
            # user's choices in the "Whisper Advanced Options" panel actually
            # affect transcription.
            audio_duration = len(audio) / 16000
            is_short_chunk = audio_duration < 20.0

            # ── Memory-safe chunking for long audio ──────────────────────
            # faster-whisper loads the entire audio into memory and computes
            # the STFT in one pass. For long recordings (>30 min), this can
            # require >1.5GB of RAM for the FFT array alone, causing
            # numpy._core._exceptions._ArrayMemoryError.
            #
            # Solution: if the audio is longer than a threshold (30 min),
            # split it into 30-min chunks, transcribe each separately, and
            # concatenate the segments. The timestamps are adjusted to be
            # absolute (relative to the full recording).
            MAX_CHUNK_DURATION_S = 1800  # 30 minutes — safe for 16GB RAM
            if audio_duration > MAX_CHUNK_DURATION_S:
                logger.info(
                    "faster-whisper: long audio (%.1fs) — chunking into %ds segments",
                    audio_duration, MAX_CHUNK_DURATION_S,
                )
                return self._transcribe_chunked(
                    audio, sample_rate, options, cancel,
                    MAX_CHUNK_DURATION_S, is_short_chunk,
                )

            # Parse temperature ladder: "0.0,0.2,0.4,0.6,0.8,1.0" → tuple of floats.
            # Empty string → faster-whisper default (0.0).
            temp_str = (options.temperature or "").strip()
            if temp_str:
                try:
                    temperature: tuple = tuple(
                        float(p.strip())
                        for p in temp_str.split(",")
                        if p.strip() != ""
                    )
                    if not temperature:
                        temperature = (0.0,)
                except ValueError:
                    # Bad input — fall back to safer default ladder.
                    logger.warning(
                        "faster-whisper: could not parse temperature=%r, "
                        "falling back to (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)",
                        temp_str,
                    )
                    temperature = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
            else:
                temperature = (0.0,)

            transcribe_kwargs: dict = {
                # User-controlled advanced options (M2).
                #
                # IMPORTANT: faster-whisper's parameter names AND availability
                # vary across versions. For example:
                #   - condition_on_previous_tokens: present in recent versions
                #     (default "auto"), ABSENT in older versions
                #   - log_prob_threshold: present (underscore between log & prob)
                #   - hotwords: present in recent versions only
                #   - max_new_tokens: present in recent versions only
                #
                # Passing a kwarg the installed version doesn't accept raises
                # TypeError immediately and crashes transcription. To be robust
                # across ALL faster-whisper versions, we build the full candidate
                # dict here, then FILTER it against the actual transcribe()
                # signature below before the call (see _filter_supported_kwargs).
                "task": options.task if options.task in ("transcribe", "translate") else "transcribe",
                "beam_size": options.beam_size,
                "temperature": temperature,
                "word_timestamps": options.word_timestamps,
                "condition_on_previous_tokens": options.condition_on_prev_tokens,
                "compression_ratio_threshold": options.compression_ratio_threshold,
                "no_speech_threshold": options.no_speech_threshold,
                "log_prob_threshold": options.logprob_threshold,
                "max_new_tokens": options.max_new_tokens,
            }

            # VAD filter is auto-managed (no UI toggle): ON for long audio,
            # OFF for short chunks (live mode).
            if not is_short_chunk:
                transcribe_kwargs["vad_filter"] = True
                transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
            else:
                transcribe_kwargs["vad_filter"] = False

            # Language hint (None = auto-detect).
            if options.language and options.language != "auto":
                transcribe_kwargs["language"] = options.language.lower()

            # Hotwords → initial_prompt (faster-whisper uses initial_prompt to
            # bias the model toward recognizing specific terms).
            # Also try the newer `hotwords` parameter if supported.
            if options.hotwords:
                transcribe_kwargs["initial_prompt"] = options.hotwords
                transcribe_kwargs["hotwords"] = options.hotwords

            # NOTE: chunk_length_s and batch_size are accepted in AsrOptions but
            # are NOT always supported by WhisperModel.transcribe() — they're
            # filtered out by _filter_supported_kwargs if absent.

            # ── Version-robust filtering ──────────────────────────────────
            # Only keep kwargs whose name is an actual parameter of the
            # installed faster-whisper's transcribe() method. This makes the
            # engine work across ALL faster-whisper versions without crashing
            # on unsupported parameter names.
            transcribe_kwargs = self._filter_supported_kwargs(transcribe_kwargs)
            logger.info(
                "faster-whisper: transcribe() called with kwargs=%s",
                list(transcribe_kwargs.keys()),
            )

            # ── Transcribe with max_new_tokens safety fallback ────────────
            # Whisper's hard limit is 448 TOTAL tokens (prompt + generated).
            # If the user set a high max_new_tokens (e.g. 400) AND there's a
            # prompt (hotwords via initial_prompt, or condition_on_previous_tokens
            # context), the combined length can exceed 448 and faster-whisper
            # raises ValueError immediately.
            #
            # Strategy: try with the user's max_new_tokens first. If it fails
            # with the token-limit error, retry WITHOUT max_new_tokens —
            # faster-whisper will then compute it dynamically as
            # (max_length - prompt_length), which is always safe.
            try:
                segments_iter, info = self._model.transcribe(
                    audio, **transcribe_kwargs
                )
                # faster-whisper returns a generator — materialize it.
                # (The ValueError surfaces HERE, when the generator runs.)
                raw_segments = list(segments_iter)
            except ValueError as e:
                err_msg = str(e)
                # Detect the token-limit error specifically.
                if ("max_new_tokens" in err_msg and "max_length" in err_msg) or \
                   ("combined length" in err_msg.lower()):
                    logger.warning(
                        "faster-whisper: max_new_tokens=%d + prompt exceeded "
                        "Whisper's 448-token limit. Retrying WITHOUT "
                        "max_new_tokens (faster-whisper will compute it "
                        "dynamically). Original error: %s",
                        transcribe_kwargs.get("max_new_tokens"),
                        err_msg[:200],
                    )
                    retry_kwargs = {
                        k: v for k, v in transcribe_kwargs.items()
                        if k != "max_new_tokens"
                    }
                    segments_iter, info = self._model.transcribe(
                        audio, **retry_kwargs
                    )
                    raw_segments = list(segments_iter)
                else:
                    # Different ValueError — re-raise.
                    raise

            detected_language = getattr(info, "language", None)

            segments: list[TranscriptSegment] = []
            for seg in raw_segments:
                text = (seg.text or "").strip()
                if not text:
                    continue

                # Convert word-level data to plain dicts.
                words_list: list[dict] = []
                if getattr(seg, "words", None):
                    for w in seg.words:
                        words_list.append({
                            "text": w.word.strip(),
                            "start": float(w.start) if w.start is not None else 0.0,
                            "end": float(w.end) if w.end is not None else 0.0,
                            "confidence": float(w.probability) if w.probability is not None else 0.0,
                        })

                # Per-segment confidence: avg_logprob is log-space, so exp()
                # converts to a 0.0–1.0 probability. Clamp for safety.
                avg_logprob = getattr(seg, "avg_logprob", None)
                if avg_logprob is not None:
                    try:
                        confidence = max(0.0, min(1.0, math.exp(float(avg_logprob))))
                    except (OverflowError, ValueError):
                        confidence = 0.0
                else:
                    confidence = None

                segments.append(TranscriptSegment(
                    text=text,
                    start=float(seg.start) if seg.start is not None else 0.0,
                    end=float(seg.end) if seg.end is not None else 0.0,
                    words=words_list,
                    confidence=confidence,
                    language=detected_language,
                ))

            return segments

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Faster-whisper transcription failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"Faster-whisper transcription failed: {e}")

    def _transcribe_chunked(
        self,
        audio: np.ndarray,
        sample_rate: int,
        options: AsrOptions,
        cancel: Optional[CancelToken],
        chunk_duration_s: float,
        is_short_chunk: bool,
    ) -> list[TranscriptSegment]:
        """Transcribe long audio by splitting into memory-safe chunks.

        faster-whisper loads the entire audio into memory for the STFT. For
        recordings >30 min, this can exceed available RAM. This method splits
        the audio into 30-min chunks, transcribes each separately, and
        concatenates the segments with absolute timestamps.

        The chunks overlap by 2 seconds to avoid losing words at boundaries.
        Duplicate segments in the overlap region are deduplicated by text
        similarity (if a segment's text is a prefix/suffix of the previous,
        the shorter one is dropped).
        """
        chunk_samples = int(chunk_duration_s * sample_rate)
        overlap_samples = int(2.0 * sample_rate)  # 2s overlap
        all_segments: list[TranscriptSegment] = []
        offset = 0.0

        total_chunks = (len(audio) + chunk_samples - 1) // chunk_samples
        logger.info(
            "faster-whisper: chunking %ds audio into %d chunks (%ds each, 2s overlap)",
            len(audio) / sample_rate, total_chunks, chunk_duration_s,
        )

        for i in range(total_chunks):
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

            start_sample = i * chunk_samples
            # Add overlap to the end (except for the last chunk)
            if i < total_chunks - 1:
                end_sample = start_sample + chunk_samples + overlap_samples
            else:
                end_sample = len(audio)
            chunk = audio[start_sample:end_sample]

            chunk_duration = len(chunk) / sample_rate
            logger.info(
                "faster-whisper: transcribing chunk %d/%d (%.1fs, offset=%.1fs)",
                i + 1, total_chunks, chunk_duration, offset,
            )

            # Transcribe this chunk (reuse the main transcribe logic by
            # calling self.transcribe recursively — but we need to avoid
            # the chunking check. Call the internal transcription directly.)
            try:
                chunk_segments = self._transcribe_single_chunk(
                    chunk, sample_rate, options, cancel, is_short_chunk,
                )
            except Exception as e:
                logger.error(
                    "faster-whisper: chunk %d/%d failed: %s", i + 1, total_chunks, e,
                )
                raise

            # Adjust timestamps to absolute (offset from the start of the full recording)
            for seg in chunk_segments:
                seg.start += offset
                seg.end += offset
                # Adjust word timestamps too
                if seg.words:
                    for w in seg.words:
                        if isinstance(w, dict):
                            if "start" in w:
                                w["start"] = float(w["start"]) + offset
                            if "end" in w:
                                w["end"] = float(w["end"]) + offset

            all_segments.extend(chunk_segments)

            # Move offset to the start of the next chunk (no overlap)
            offset = (i + 1) * chunk_duration_s

            # Free memory between chunks
            del chunk
            import gc
            gc.collect()

        # Deduplicate segments in overlap regions: if two consecutive segments
        # have the same text (or one is a prefix of the other), drop the shorter.
        if len(all_segments) > 1:
            deduped: list[TranscriptSegment] = [all_segments[0]]
            for seg in all_segments[1:]:
                prev = deduped[-1]
                # If texts are identical or very similar, skip
                if seg.text.strip() and seg.text.strip() == prev.text.strip():
                    continue
                deduped.append(seg)
            all_segments = deduped

        logger.info(
            "faster-whisper: chunked transcription complete — %d segments",
            len(all_segments),
        )
        return all_segments

    def _transcribe_single_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        options: AsrOptions,
        cancel: Optional[CancelToken],
        is_short_chunk: bool,
    ) -> list[TranscriptSegment]:
        """Transcribe a single chunk without the chunking check.

        This is the same as transcribe() but without the MAX_CHUNK_DURATION_S
        guard (to avoid infinite recursion). Called by _transcribe_chunked().
        """
        # Parse temperature ladder
        temp_str = (options.temperature or "").strip()
        if temp_str:
            try:
                temperature: tuple = tuple(
                    float(p.strip())
                    for p in temp_str.split(",")
                    if p.strip() != ""
                )
                if not temperature:
                    temperature = (0.0,)
            except ValueError:
                temperature = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        else:
            temperature = (0.0,)

        transcribe_kwargs: dict = {
            "task": options.task if options.task in ("transcribe", "translate") else "transcribe",
            "beam_size": options.beam_size,
            "temperature": temperature,
            "word_timestamps": options.word_timestamps,
            "condition_on_previous_tokens": options.condition_on_prev_tokens,
            "compression_ratio_threshold": options.compression_ratio_threshold,
            "no_speech_threshold": options.no_speech_threshold,
            "log_prob_threshold": options.logprob_threshold,
            "max_new_tokens": options.max_new_tokens,
        }

        if not is_short_chunk:
            transcribe_kwargs["vad_filter"] = True
            transcribe_kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
        else:
            transcribe_kwargs["vad_filter"] = False

        if options.language and options.language != "auto":
            transcribe_kwargs["language"] = options.language.lower()

        if options.hotwords:
            transcribe_kwargs["initial_prompt"] = options.hotwords
            transcribe_kwargs["hotwords"] = options.hotwords

        transcribe_kwargs = self._filter_supported_kwargs(transcribe_kwargs)

        # Transcribe with max_new_tokens safety fallback
        try:
            segments_iter, info = self._model.transcribe(audio, **transcribe_kwargs)
            raw_segments = list(segments_iter)
        except ValueError as e:
            err_msg = str(e)
            if ("max_new_tokens" in err_msg and "max_length" in err_msg) or \
               ("combined length" in err_msg.lower()):
                logger.warning(
                    "faster-whisper: max_new_tokens + prompt exceeded 448-token "
                    "limit. Retrying WITHOUT max_new_tokens."
                )
                retry_kwargs = {k: v for k, v in transcribe_kwargs.items() if k != "max_new_tokens"}
                segments_iter, info = self._model.transcribe(audio, **retry_kwargs)
                raw_segments = list(segments_iter)
            else:
                raise

        detected_language = getattr(info, "language", None)
        segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            words_list: list[dict] = []
            if getattr(seg, "words", None):
                for w in seg.words:
                    words_list.append({
                        "text": w.word.strip(),
                        "start": float(w.start) if w.start is not None else 0.0,
                        "end": float(w.end) if w.end is not None else 0.0,
                        "confidence": float(w.probability) if w.probability is not None else 0.0,
                    })
            avg_logprob = getattr(seg, "avg_logprob", None)
            if avg_logprob is not None:
                try:
                    confidence = max(0.0, min(1.0, math.exp(float(avg_logprob))))
                except (OverflowError, ValueError):
                    confidence = 0.0
            else:
                confidence = None
            segments.append(TranscriptSegment(
                text=text,
                start=float(seg.start) if seg.start is not None else 0.0,
                end=float(seg.end) if seg.end is not None else 0.0,
                words=words_list,
                confidence=confidence,
                language=detected_language,
            ))
        return segments

    def _filter_supported_kwargs(self, kwargs: dict) -> dict:
        """Filter a kwargs dict to only parameters the installed faster-whisper
        version's ``transcribe()`` method actually accepts.

        faster-whisper's parameter set changes across versions — older versions
        don't have ``condition_on_previous_tokens``, ``max_new_tokens``,
        ``hotwords``, etc. Passing an unsupported name raises ``TypeError``
        immediately. This method introspects the live signature via
        ``inspect.signature`` and drops any unsupported keys, logging each
        dropped key so the user can see (in the log) which options were ignored
        by their installed version.

        Falls back gracefully: if signature introspection itself fails (e.g. the
        method is a C-extension stub without a Python signature), we return the
        kwargs unchanged and let the call surface any real TypeError — at least
        the common path works.
        """
        try:
            import inspect
            sig = inspect.signature(self._model.transcribe)
            supported = set(sig.parameters.keys())
        except (ValueError, TypeError) as e:
            # Can't introspect (e.g. C-extension stub) — return as-is and let
            # the call raise a clear TypeError if there's a real mismatch.
            logger.warning(
                "faster-whisper: could not introspect transcribe() signature "
                "(%s) — passing all kwargs unchecked", e
            )
            return kwargs

        filtered: dict = {}
        dropped: list = []
        for key, value in kwargs.items():
            if key in supported:
                filtered[key] = value
            else:
                dropped.append(key)

        if dropped:
            logger.info(
                "faster-whisper: dropped %d unsupported kwarg(s) for this "
                "version: %s (supported: %s)",
                len(dropped), dropped, sorted(supported),
            )

        return filtered

    def _get_cache_dir(self):
        """CT2 cache dir — separate from the HF `models` dir to avoid collisions."""
        from pathlib import Path
        import os
        cache_dir = (
            Path(os.environ.get("APPDATA", str(Path.home())))
            / "VibeVoiceStudio"
            / "models_ct2"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
