"""VibeVoice Studio — Whisper ASR Engine

First implementation of the AsrEngine interface using Whisper Large V3 Turbo.
This engine is completely model-agnostic from the pipeline's perspective —
the pipeline never knows it's Whisper.
"""
from __future__ import annotations

import sys
import types as _types
from typing import Optional
import numpy as np

# ─────────────────────────────────────────────────────────────────────────
# Block torchcodec BEFORE transformers is imported.
#
# torchcodec is installed (pyannote.audio dependency) but its DLLs don't load
# on Windows. When the transformers ASR pipeline tries `import torchcodec`
# in its preprocess() method, it raises a 300-line RuntimeError.
#
# We don't use torchcodec — we pass in-memory numpy arrays. Block the import
# so transformers falls back to librosa-based audio loading.
#
# IMPORTANT: the fake module MUST have a __spec__ attribute (ModuleSpec),
# otherwise transformers' importlib.util.find_spec("torchcodec") raises
# "ValueError: torchcodec.__spec__ is None".
# ─────────────────────────────────────────────────────────────────────────
if "torchcodec" not in sys.modules:
    import importlib.util as _util
    import types as _types

    _fake = _types.ModuleType("torchcodec")
    _fake.__path__ = []
    _fake.__version__ = "0.0.0-blocked"
    _fake.__file__ = None
    # Leave __spec__ as None — we patch find_spec below to return None too

    for _sub in ("decoders", "encoders", "samplers", "transforms", "_core"):
        _submod = _types.ModuleType(f"torchcodec.{_sub}")
        sys.modules[f"torchcodec.{_sub}"] = _submod

    sys.modules["torchcodec"] = _fake

    # Patch find_spec to return None for torchcodec so transformers'
    # is_torchcodec_available() returns False (falls back to librosa)
    _orig_find_spec = _util.find_spec
    def _patched_find_spec(name, *args, **kwargs):
        if name == "torchcodec" or name.startswith("torchcodec."):
            return None
        return _orig_find_spec(name, *args, **kwargs)
    _util.find_spec = _patched_find_spec

from ..types import TranscriptSegment, AsrOptions, EngineInfo, CancelToken
from ..engines import AsrEngine, EngineLoadError, EngineRuntimeError, UnsupportedLanguageError


class WhisperAsrEngine(AsrEngine):
    """Whisper Large V3 Turbo implementation of AsrEngine."""

    def __init__(self, model_id: str = "openai/whisper-large-v3-turbo"):
        self._model_id = model_id
        self._pipeline = None
        self._model = None
        self._processor = None
        self._device = None
        self._initialized = False

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="Whisper Large V3 Turbo",
            version="809M",
            device=self._device or "cuda",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,
        )

    def initialize(self) -> None:
        """Validate dependencies."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            self._initialized = True
        except ImportError as e:
            raise EngineLoadError(f"Missing dependency: {e}")

    def load(self) -> None:
        """Load Whisper model into GPU memory."""
        if self._pipeline is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            import torch
            from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
            from ...utils.gpu import get_device

            device = get_device()
            dtype = torch.float16

            cache_dir = self._get_cache_dir()
            # Try local_files_only=True first to skip HF HEAD requests
            # (the model is cached after first download). Fall back to
            # normal load if cache is empty.
            try:
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self._model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
                    cache_dir=str(cache_dir), local_files_only=True)
                self._processor = AutoProcessor.from_pretrained(
                    self._model_id, cache_dir=str(cache_dir), local_files_only=True)
            except Exception:
                # Cache miss — download from HF
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self._model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
                    cache_dir=str(cache_dir))
                self._processor = AutoProcessor.from_pretrained(
                    self._model_id, cache_dir=str(cache_dir))
            self._model = self._model.to(device)

            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=self._model,
                tokenizer=self._processor.tokenizer,
                feature_extractor=self._processor.feature_extractor,
                device=device,
            )
            self._device = device
        except Exception as e:
            raise EngineLoadError(f"Failed to load Whisper: {e}")

    def unload(self) -> None:
        """Free GPU memory."""
        import gc, torch
        self._pipeline = None
        self._model = None
        self._processor = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_ready(self) -> bool:
        return self._pipeline is not None

    def transcribe(self, audio: np.ndarray, sample_rate: int,
                   options: AsrOptions,
                   cancel: Optional[CancelToken] = None) -> list[TranscriptSegment]:
        """Transcribe audio using Whisper pipeline."""
        if not self.is_ready():
            raise EngineRuntimeError("Whisper engine not loaded. Call load() first.")

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        try:
            kwargs = {
                "return_timestamps": True,
                # Use 30s chunks (Whisper's natural chunk size).
                # 15s was too aggressive - it fragmented sentences into 5-6 pieces.
                # 30s gives the model enough context to produce coherent sentences.
                # Speaker diarization still works because Pyannote runs on the
                # full audio (not per-chunk) and assigns speakers by overlap.
                "chunk_length_s": 30,
                "ignore_warning": True,
            }

            if options.language and options.language != "auto":
                lang_name = self._lang_code_to_name(options.language)
                if lang_name:
                    kwargs["language"] = lang_name

            generate_kwargs = {
                # Reduced from 400 to 300 to leave room for condition_on_prev_tokens
                # (which adds ~100 tokens to decoder_input_ids). The combined
                # length must stay under Whisper's max_target_positions (448).
                "max_new_tokens": 300,
                # M1: num_beams=1 (greedy, fast). Previous value was 5 which
                # made Whisper ~3x slower for negligible quality gain on
                # Hungarian speech. Greedy decoding is also more deterministic.
                "num_beams": 1,
                # M1: condition_on_prev_tokens=False (prevents crash).
                # When True, transformers adds prompt tokens to decoder_input_ids
                # and the combined length can exceed 448 on long audio, crashing
                # with "IndexError: index out of range in self".
                # Disabled for stability — quality impact is minimal with greedy
                # decoding and chunked transcription.
                "condition_on_prev_tokens": False,
                # Compression ratio threshold - reject outputs with too much
                # repetition (default 1.35 is too lenient, 1.0 is strict).
                "compression_ratio_threshold": 2.4,
                # Temperature fallback ladder - start with 0.0 (greedy/deterministic)
                # and fall back to higher temperatures if the model is uncertain.
                "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                # Logprob threshold - reject outputs with low confidence.
                "logprob_threshold": -1.0,
                # No speech threshold - skip segments that are likely silence.
                "no_speech_threshold": 0.6,
                # Suppress tokens - avoid common hallucinations (Thank you,
                # subtitles, etc.). Token 50360 = "Thank you" in Whisper.
                "suppress_tokens": [-1],
            }
            kwargs["generate_kwargs"] = generate_kwargs

            result = self._pipeline(audio, **kwargs)

            segments = []
            for chunk in result.get("chunks", []):
                ts = chunk.get("timestamp", (None, None))
                start = ts[0] if ts[0] is not None else 0.0
                end = ts[1] if ts[1] is not None else 0.0
                text = chunk.get("text", "").strip()
                if text:
                    segments.append(TranscriptSegment(
                        text=text,
                        start=float(start),
                        end=float(end),
                        language=result.get("language"),
                    ))

            if not segments and result.get("text"):
                segments.append(TranscriptSegment(
                    text=result["text"].strip(),
                    start=0.0,
                    end=len(audio) / sample_rate,
                    language=result.get("language"),
                ))

            return segments

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Whisper transcription failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"Whisper transcription failed: {e}")

    def _get_cache_dir(self):
        from pathlib import Path
        import os
        cache_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / "VibeVoiceStudio" / "models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    @staticmethod
    def _lang_code_to_name(code: str) -> Optional[str]:
        mapping = {
            "en": "english", "zh": "chinese", "es": "spanish", "fr": "french",
            "de": "german", "ja": "japanese", "ko": "korean", "ru": "russian",
            "ar": "arabic", "hi": "hindi", "pt": "portuguese", "it": "italian",
            "hu": "hungarian", "nl": "dutch", "pl": "polish", "cs": "czech",
            "sk": "slovak", "ro": "romanian", "el": "greek", "sv": "swedish",
            "da": "danish", "fi": "finnish", "no": "norwegian", "tr": "turkish",
            "uk": "ukrainian", "vi": "vietnamese", "th": "thai",
            "id": "indonesian", "ms": "malay", "tl": "filipino",
        }
        return mapping.get(code.lower())
