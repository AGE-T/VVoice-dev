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
    AsrEngine, EngineLoadError, EngineRuntimeError,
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
            segments: list[TranscriptSegment] = []
            for start, end in self._split_points(audio):
                offset = start / 16000
                for seg in self._transcribe_part(audio[start:end], options, cancel):
                    seg.start += offset
                    seg.end += offset
                    for w in seg.words:
                        w["start"] += offset
                        w["end"] += offset
                    segments.append(seg)
            return segments
        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Faster-whisper transcription failed: {e}") from e
        except Exception as e:
            raise EngineRuntimeError(f"Faster-whisper transcription failed: {e}") from e

    # faster-whisper computes the spectrogram of everything it is given in one
    # go; 97 minutes needed 1.7 GB for a single array and failed.
    MAX_PART_S = 1800
    # The cut is made at the quietest moment of the last seconds of a part.
    CUT_SEARCH_S = 30

    @classmethod
    def _split_points(cls, audio: np.ndarray) -> list[tuple[int, int]]:
        """(start, end) sample ranges that cover the audio without overlap."""
        limit, search, win = cls.MAX_PART_S * 16000, cls.CUT_SEARCH_S * 16000, 4800
        parts, start = [], 0
        while len(audio) - start > limit:
            lo = start + limit - search
            tail = audio[lo:start + limit]
            n = len(tail) // win
            energy = np.square(tail[:n * win]).reshape(n, win).mean(axis=1)
            cut = lo + int(np.argmin(energy)) * win + win // 2
            parts.append((start, cut))
            start = cut
        parts.append((start, len(audio)))
        return parts

    @staticmethod
    def _parse_temperature(value) -> tuple:
        """"0.0,0.2,0.4" -> (0.0, 0.2, 0.4)."""
        try:
            temps = tuple(float(p) for p in str(value or "").split(",") if p.strip())
        except ValueError:
            logger.warning("faster-whisper: bad temperature %r, using the default", value)
            return (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        return temps or (0.0,)

    def _build_kwargs(self, options: AsrOptions, duration_s: float) -> dict:
        kwargs: dict = {
            "task": options.task if options.task in ("transcribe", "translate") else "transcribe",
            "beam_size": options.beam_size,
            "temperature": self._parse_temperature(options.temperature),
            "word_timestamps": options.word_timestamps,
            # The name in faster-whisper is ..._text. Under any other name the
            # filter below drops it and the library default (True) applies.
            "condition_on_previous_text": options.condition_on_prev_tokens,
            "compression_ratio_threshold": options.compression_ratio_threshold,
            "no_speech_threshold": options.no_speech_threshold,
            "log_prob_threshold": options.logprob_threshold,
            "max_new_tokens": options.max_new_tokens,
            # The VAD filter cuts into speech on short live chunks.
            "vad_filter": duration_s >= 20.0,
        }
        if kwargs["vad_filter"]:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": 500}
        if options.language and options.language != "auto":
            kwargs["language"] = options.language.lower()
        if options.hotwords:
            kwargs["initial_prompt"] = options.hotwords
            kwargs["hotwords"] = options.hotwords
        return self._filter_supported_kwargs(kwargs)

    def _transcribe_part(self, audio, options, cancel) -> list[TranscriptSegment]:
        kwargs = self._build_kwargs(options, len(audio) / 16000)
        try:
            return self._run_model(audio, kwargs, cancel)
        except ValueError as e:
            # Prompt + max_new_tokens may exceed Whisper's 448 tokens; without
            # max_new_tokens faster-whisper works out a safe value itself.
            msg = str(e).lower()
            if "max_new_tokens" not in msg and "combined length" not in msg:
                raise
            logger.warning("faster-whisper: retrying without max_new_tokens: %s", msg[:200])
            kwargs.pop("max_new_tokens", None)
            return self._run_model(audio, kwargs, cancel)

    def _run_model(self, audio, kwargs, cancel) -> list[TranscriptSegment]:
        segments_iter, info = self._model.transcribe(audio, **kwargs)
        language = getattr(info, "language", None)
        out: list[TranscriptSegment] = []
        # The work happens while iterating, so this is where Cancel can act.
        for seg in segments_iter:
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")
            text = (seg.text or "").strip()
            if not text:
                continue
            words = [
                {
                    "text": w.word.strip(),
                    "start": float(w.start or 0.0),
                    "end": float(w.end or 0.0),
                    "confidence": float(w.probability or 0.0),
                }
                for w in (getattr(seg, "words", None) or [])
            ]
            avg_logprob = getattr(seg, "avg_logprob", None)
            confidence = None
            if avg_logprob is not None:
                confidence = min(1.0, math.exp(min(0.0, float(avg_logprob))))
            out.append(TranscriptSegment(
                text=text, start=float(seg.start or 0.0), end=float(seg.end or 0.0),
                words=words, confidence=confidence, language=language,
            ))
        return out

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
