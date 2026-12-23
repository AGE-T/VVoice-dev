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
            name=f"CrisperWhisper 2.0 {self._model_size.capitalize()}",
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
                self._local_or_repo(self._model_id),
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

    @staticmethod
    def _local_or_repo(model_id: str) -> str:
        """The folder filled by the Downloads page if it is complete, else the
        repo id (which would download the model a second time)."""
        from ....downloaders.huggingface_downloader import get_model_path
        path = get_model_path(model_id)
        complete = (path / "config.json").exists() and any(path.glob("*.safetensors")) \
            and not any(path.glob(".cache/huggingface/download/*.incomplete"))
        return str(path) if complete else model_id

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

            language = options.language
            if not language or language == "auto":
                language = self._detect_language(audio)
                logger.info("CrisperWhisper: detected language %s", language)

            transcribe_kwargs = {
                "language": language,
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

            language = getattr(result, "language", None)
            segments = self._segments_from_words(getattr(result, "words", None), language)
            if not segments:
                logger.warning("CrisperWhisper: no word timestamps, using chunk times")
                segments = self._segments_from_chunks(result, audio_duration, language)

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

    # A segment ends at a sentence end, at a pause, or when it gets long.
    SEGMENT_PAUSE_S = 0.8
    SEGMENT_MAX_S = 12.0

    @classmethod
    def _segments_from_words(cls, words, language) -> list[TranscriptSegment]:
        """Sentence-sized segments with the real word times.

        One segment per 30 s chunk could carry only one speaker label, which
        hid every speaker change inside the chunk.
        """
        segments: list[TranscriptSegment] = []
        current: list[dict] = []

        def flush():
            if current:
                segments.append(TranscriptSegment(
                    text=" ".join(w["text"] for w in current),
                    start=current[0]["start"], end=current[-1]["end"],
                    words=list(current), language=language, confidence=None,
                ))
                current.clear()

        for word in words or []:
            text = (word.word or "").strip()
            if not text or word.start is None:
                continue
            start = float(word.start)
            end = max(start, float(word.end if word.end is not None else start))
            if current and (start - current[-1]["end"] > cls.SEGMENT_PAUSE_S
                            or end - current[0]["start"] > cls.SEGMENT_MAX_S):
                flush()
            current.append({"text": text, "start": start, "end": end, "confidence": None})
            if text.rstrip("\"'”’»)").endswith((".", "!", "?", "…")):
                flush()
        flush()
        return segments

    @staticmethod
    def _segments_from_chunks(result, duration, language) -> list[TranscriptSegment]:
        """Fallback without word times: the chunks (start_sec / end_sec)."""
        segments = [
            TranscriptSegment(text=c.text.strip(), start=float(c.start_sec),
                              end=float(c.end_sec), language=language)
            for c in (getattr(result, "chunks", None) or []) if (c.text or "").strip()
        ]
        text = (getattr(result, "text", "") or "").strip()
        if not segments and text:
            segments = [TranscriptSegment(text=text, start=0.0, end=duration or 1.0,
                                          language=language)]
        return segments

    def _detect_language(self, audio: np.ndarray) -> str:
        """Detect the spoken language; CrisperWhisper itself has no "auto".

        Looks at up to three 30 s windows and takes the most probable one.
        """
        import torch
        engine = self._model._engine
        lang_ids = engine._lang_ids
        ids = torch.tensor(list(lang_ids.values()), device=engine.device)
        window = 30 * 16000
        last = max(0, len(audio) - window)
        scores = torch.zeros(len(ids), device=engine.device)
        with torch.no_grad():
            for start in sorted({0, last // 2, last}):
                features = engine.extract_features(audio[start:start + window])
                logits = engine.model(
                    input_features=features,
                    decoder_input_ids=torch.tensor([[engine.sot_id]], device=engine.device),
                ).logits[0, -1]
                scores += logits[ids].float().softmax(-1)
        return list(lang_ids)[int(scores.argmax())]
