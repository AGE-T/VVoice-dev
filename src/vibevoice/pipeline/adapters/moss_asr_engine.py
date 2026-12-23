"""VibeVoice Studio — MOSS ASR Engine

Pipeline adapter that wraps the existing async `MossAdapter` (which takes a
file path) behind the pipeline's `AsrEngine` interface (which takes a numpy
array + sample rate).

This is the ASR engine used by the **MOSS End-to-End** transcription mode:
MOSS performs ASR + speaker diarization + timestamps in a single pass, so
the pipeline runs this engine followed by `PassthroughAlignmentEngine` +
`PassthroughSpeakerEngine` (the speaker labels are already embedded in the
ASR output and copied into the segments here).

The bridge works as follows:
    1. `load()`     — instantiates a `MossAdapter` and drives its async
                        `load()` via a one-shot asyncio loop.
    2. `transcribe()` — writes the numpy audio to a temp WAV file
                        (soundfile), calls `MossAdapter._transcribe_sync`
                        (the synchronous entry point already used by the
                        async adapter internally), and converts the
                        returned `AsrSegment` objects to pipeline
                        `TranscriptSegment` objects.
"""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import Optional

import numpy as np

from ..types import TranscriptSegment, AsrOptions, EngineInfo, CancelToken
from ..engines import AsrEngine, EngineLoadError, EngineRuntimeError
from ...asr.adapters.moss_adapter import MossAdapter
from ...asr.models import get_model_meta
from ...asr.types import AsrTranscribeOptions

logger = logging.getLogger(__name__)


class MossAsrEngine(AsrEngine):
    """Pipeline ASR engine wrapping the legacy async `MossAdapter`.

    MOSS does ASR + speaker diarization + timestamps in one pass, so the
    returned segments already contain `speaker` and precise `start`/`end`
    fields. The downstream pass-through alignment + speaker engines are
    no-ops in this mode.
    """

    MODEL_ID = "moss-transcribe-diarize"

    def __init__(self, model_id: str = MODEL_ID):
        self._model_id = model_id
        self._moss_adapter: Optional[MossAdapter] = None
        self._device: Optional[str] = None
        self._initialized = False

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="MOSS Transcribe-Diarize",
            version="0.9B",
            device=self._device or "cuda",
            supports_batch=False,
            supports_streaming=False,
            supports_hungarian=True,
        )

    def initialize(self) -> None:
        """Validate dependencies and resolve the model metadata."""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            meta = get_model_meta(self._model_id)
            if meta is None:
                raise EngineLoadError(
                    f"Unknown model id: {self._model_id} — not in MODEL_REGISTRY"
                )
            self._meta = meta
            self._initialized = True
            logger.info("MossAsrEngine initialized (model=%s).", self._model_id)
        except EngineLoadError:
            raise
        except ImportError as e:
            raise EngineLoadError(f"Missing dependency: {e}")
        except Exception as e:
            raise EngineLoadError(f"MossAsrEngine initialize failed: {e}")

    def load(self) -> None:
        """Instantiate the MossAdapter and drive its async load() in a loop."""
        if self._moss_adapter is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            logger.info("MossAsrEngine.load() — creating MossAdapter…")
            self._moss_adapter = MossAdapter(self._meta)

            # Drive the async load() coroutine in a fresh event loop.
            # The MossAdapter.load() downloads the model + loads processor
            # and model weights, applying the modelscope workaround.
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self._moss_adapter.load())
            finally:
                try:
                    loop.close()
                except Exception:
                    pass

            try:
                from ...utils.gpu import get_device
                self._device = get_device()
            except Exception:
                self._device = "cuda"

            logger.info("MossAsrEngine loaded successfully on %s.", self._device)
        except Exception as e:
            logger.exception("MossAsrEngine.load() failed: %s", e)
            raise EngineLoadError(f"Failed to load MOSS model: {e}")

    def unload(self) -> None:
        """Free GPU memory by unloading the underlying MossAdapter."""
        if self._moss_adapter is None:
            return
        try:
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                loop.run_until_complete(self._moss_adapter.unload())
            finally:
                try:
                    loop.close()
                except Exception:
                    pass
        except Exception as e:
            logger.warning("MossAsrEngine unload error: %s", e)
        finally:
            self._moss_adapter = None
            self._device = None
            import gc
            try:
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def is_ready(self) -> bool:
        if self._moss_adapter is None:
            return False
        try:
            from ...asr.types import AsrAdapterState
            return self._moss_adapter.get_state() == AsrAdapterState.READY
        except Exception:
            return False

    def transcribe(self, audio: np.ndarray, sample_rate: int,
                   options: AsrOptions,
                   cancel: Optional[CancelToken] = None) -> list[TranscriptSegment]:
        """Transcribe audio by writing it to a temp WAV file and delegating
        to the MossAdapter's sync entry point.

        Args:
            audio: (N,) float32 mono audio (any sample rate — we resample
                to 16kHz on write because MOSS requires 16kHz mono).
            sample_rate: input sample rate.
            options: pipeline AsrOptions (language, hotwords).
            cancel: optional cancellation token.

        Returns:
            List of TranscriptSegment with text, start, end, speaker, language.
        """
        if not self.is_ready():
            raise EngineRuntimeError(
                "MOSS engine not loaded. Call load() first."
            )

        if cancel and cancel.is_cancelled:
            raise RuntimeError("Cancelled")

        # Build AsrTranscribeOptions for the legacy adapter.
        # MOSS always diarizes (diarization=True), but the rest of the
        # MOSS-specific options flow through from the pipeline AsrOptions
        # (set by the UI → PipelineWorker → MossAsrEngine).
        asr_options = AsrTranscribeOptions(
            language=options.language or "auto",
            hotwords=options.hotwords or "",
            diarization=True,  # MOSS always diarizes
            moss_include_speakers=options.moss_include_speakers,
            moss_include_timestamps=options.moss_include_timestamps,
            moss_max_new_tokens=options.moss_max_new_tokens,
            moss_num_beams=options.moss_num_beams,
            moss_do_sample=options.moss_do_sample,
            moss_temperature=options.moss_temperature,
            moss_top_k=options.moss_top_k,
            moss_top_p=options.moss_top_p,
            moss_repetition_penalty=options.moss_repetition_penalty,
        )

        # Cancellation token callable expected by the legacy adapter.
        def _cancel_check() -> bool:
            return bool(cancel and cancel.is_cancelled)

        asr_options.cancel_token = _cancel_check

        # Write the numpy audio to a temp WAV file (MOSS expects a path).
        tmp_path: Optional[str] = None
        try:
            try:
                import soundfile as sf
            except ImportError as e:
                raise EngineRuntimeError(
                    f"soundfile is required for MOSS engine: {e}"
                )

            # Resample to 16kHz mono if needed (MOSS requires 16kHz mono).
            audio_to_write = audio
            sr_to_write = sample_rate
            if sample_rate != 16000:
                try:
                    import librosa
                    audio_to_write = librosa.resample(
                        audio.astype(np.float32),
                        orig_sr=sample_rate,
                        target_sr=16000,
                    )
                    sr_to_write = 16000
                except Exception as e:
                    logger.warning(
                        "MossAsrEngine: librosa resample failed (%s); "
                        "writing at original SR %d.", e, sample_rate
                    )

            # Make sure dtype is float32 in [-1, 1] (librosa/preprocessor
            # already normalizes, but double-check).
            if audio_to_write.dtype != np.float32:
                audio_to_write = audio_to_write.astype(np.float32)
            if len(audio_to_write.shape) > 1:
                audio_to_write = audio_to_write.mean(axis=-1)

            with tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False, prefix="vibevoice_moss_"
            ) as tmp:
                tmp_path = tmp.name
            sf.write(tmp_path, audio_to_write, sr_to_write, subtype="FLOAT")
            logger.info(
                "MossAsrEngine: wrote %d samples (%.1fs) to %s",
                len(audio_to_write),
                len(audio_to_write) / max(1, sr_to_write),
                tmp_path,
            )

            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

            # Call the sync entry point on the MossAdapter.
            # _transcribe_sync loads the audio again via librosa at 16kHz,
            # runs the model, parses the structured output, and returns an
            # AsrTranscribeResult with AsrSegment objects.
            result = self._moss_adapter._transcribe_sync(tmp_path, asr_options)

            # Convert AsrSegment list -> TranscriptSegment list.
            segments: list[TranscriptSegment] = []
            for seg in result.segments:
                segments.append(TranscriptSegment(
                    text=seg.text or "",
                    start=float(seg.start),
                    end=float(seg.end),
                    speaker=seg.speaker,
                    language=result.language,
                ))

            # Fallback: if parsing produced no segments but we have text,
            # emit a single segment spanning the full audio.
            if not segments and result.text:
                duration = len(audio_to_write) / max(1, sr_to_write)
                segments.append(TranscriptSegment(
                    text=result.text.strip(),
                    start=0.0,
                    end=duration,
                    language=result.language,
                ))

            logger.info(
                "MossAsrEngine: transcribed %d segments (%d chars).",
                len(segments),
                sum(len(s.text) for s in segments),
            )
            return segments

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"MOSS transcription failed: {e}")
        except Exception as e:
            logger.exception("MossAsrEngine.transcribe() failed: %s", e)
            raise EngineRuntimeError(f"MOSS transcription failed: {e}")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
