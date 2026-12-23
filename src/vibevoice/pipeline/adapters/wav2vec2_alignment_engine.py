"""VibeVoice Studio — wav2vec2 Alignment Engine

Forced alignment using wav2vec2 to produce word-level timestamps.
Refines ASR timestamps to precise audio positions.

Model: jonatasgrosman/wav2vec2-large-xlsr-53-hungarian (for Hungarian)
       facebook/wav2vec2-base-960h (fallback for English/other)

This engine enriches TranscriptSegment objects IN-PLACE:
- Updates start/end to precise timestamps
- Adds word-level timestamps to the words field

Known Limitations:
-----------------
Current implementation assumptions:
- Uses character-position-based heuristic alignment (not full CTC forced alignment)
- Word timestamps are evenly distributed within each segment (not acoustically aligned)
- Hungarian model quality is unknown — may produce poor alignment on Hungarian audio
- Falls back to English model if Hungarian model fails to load
- Processes the entire audio at once (no chunked alignment for very long recordings)

Expected issues:
- Word-level timestamps may be off by 0.5–2 seconds for rapid speech
- Alignment quality depends on ASR text accuracy — if ASR mishears a word,
  alignment for that word will be wrong
- Very long recordings (>30 min) may cause memory issues
- No confidence scores for alignment quality
- Not validated on Hungarian meeting recordings
- Performance not benchmarked yet

v2.0 planned improvements:
- Full CTC forced alignment (dynamic programming, not heuristic)
- Chunked processing for long recordings
- Confidence scores per word
- User-adjustable alignment parameters
"""
from __future__ import annotations

from typing import Optional
import numpy as np

from ..types import TranscriptSegment, EngineInfo, CancelToken
from ..engines import AlignmentEngine, EngineLoadError, EngineRuntimeError


class Wav2Vec2AlignmentEngine(AlignmentEngine):
    """Forced alignment using wav2vec2 CTC model.

    Takes ASR text segments + audio → produces word-level timestamps.
    Enriches TranscriptSegment objects IN-PLACE (no copies).
    """

    # Hungarian model for best alignment quality on Hungarian audio
    HUNGARIAN_MODEL = "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian"
    # Fallback multilingual model
    FALLBACK_MODEL = "facebook/wav2vec2-base-960h"

    def __init__(self, model_id: Optional[str] = None):
        self._model_id = model_id
        self._processor = None
        self._model = None
        self._device = None
        self._initialized = False
        self._tokenizer = None

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            name="wav2vec2 Alignment",
            version="1.0",
            device=self._device or "cuda",
            supports_batch=True,
            supports_streaming=False,
            supports_hungarian=True,
        )

    def initialize(self) -> None:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            self._initialized = True
        except ImportError as e:
            raise EngineLoadError(f"Missing dependency: {e}")

    def load(self) -> None:
        if self._model is not None:
            return

        if not self._initialized:
            self.initialize()

        try:
            import torch
            from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
            from ...utils.gpu import get_device

            device = get_device()

            # Try Hungarian model first, fall back to English.
            # Use local_files_only=True on the first attempt to skip the
            # 20+ HEAD requests to huggingface.co that happen on every load
            # (the model is already cached after the first download). If the
            # cache is empty, fall back to a normal download.
            model_id = self._model_id or self.HUNGARIAN_MODEL
            try:
                self._processor = Wav2Vec2Processor.from_pretrained(
                    model_id, local_files_only=True
                )
                self._model = Wav2Vec2ForCTC.from_pretrained(
                    model_id, local_files_only=True
                )
            except Exception:
                # Cache miss — download from HF (with network HEAD checks)
                try:
                    self._processor = Wav2Vec2Processor.from_pretrained(model_id)
                    self._model = Wav2Vec2ForCTC.from_pretrained(model_id)
                except Exception:
                    # Fallback to English model
                    model_id = self.FALLBACK_MODEL
                    self._processor = Wav2Vec2Processor.from_pretrained(model_id)
                    self._model = Wav2Vec2ForCTC.from_pretrained(model_id)

            self._model = self._model.to(device)
            self._model.eval()
            self._device = device
            self._tokenizer = self._processor.tokenizer
        except Exception as e:
            raise EngineLoadError(f"Failed to load wav2vec2: {e}")

    def unload(self) -> None:
        import gc, torch
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_ready(self) -> bool:
        return self._model is not None

    def align(self, segments: list[TranscriptSegment],
              audio: np.ndarray, sample_rate: int,
              cancel: Optional[CancelToken] = None) -> None:
        """Align text segments to precise audio timestamps.

        Modifies segments IN-PLACE: updates start, end, and words fields.
        """
        if not self.is_ready():
            raise EngineRuntimeError("wav2vec2 not loaded. Call load() first.")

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

            audio_tensor = torch.from_numpy(audio).to(self._device)

            # Process the entire audio through wav2vec2
            with torch.no_grad():
                inputs = self._processor(audio, sampling_rate=sample_rate, return_tensors="pt")
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
                logits = self._model(**inputs).logits

            # Get predicted token IDs
            predicted_ids = torch.argmax(logits, dim=-1)

            # Get the tokens (characters) with their frame positions
            # Each frame = 20ms (320 samples at 16kHz with stride 320)
            frame_duration = 320 / sample_rate  # ~0.02s per frame

            # Decode the full transcription (for alignment reference)
            transcription = self._processor.batch_decode(predicted_ids)[0].lower()

            # For each segment, find its position in the audio
            # by matching the segment text against the full transcription
            for seg in segments:
                if cancel and cancel.is_cancelled:
                    raise RuntimeError("Cancelled")

                seg_text = seg.text.strip().lower()
                if not seg_text:
                    continue

                # Find the segment text in the full transcription
                pos = transcription.find(seg_text)
                if pos >= 0:
                    # Approximate timestamp based on character position
                    # This is a rough alignment — v2.0 will use proper CTC forced alignment
                    char_rate = len(transcription) / (len(audio) / sample_rate)
                    seg_start = pos / char_rate if char_rate > 0 else seg.start
                    seg_end = (pos + len(seg_text)) / char_rate if char_rate > 0 else seg.end

                    # Update segment timestamps (more precise than ASR's)
                    seg.start = max(0.0, seg_start)
                    seg.end = min(len(audio) / sample_rate, seg_end)

                # Add word-level timestamps (split segment text into words)
                words = seg_text.split()
                if words and seg.end > seg.start:
                    word_duration = (seg.end - seg.start) / len(words)
                    seg.words = []
                    for i, word in enumerate(words):
                        seg.words.append({
                            "text": word,
                            "start": seg.start + i * word_duration,
                            "end": seg.start + (i + 1) * word_duration,
                        })

        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Alignment failed: {e}")
        except Exception as e:
            raise EngineRuntimeError(f"Alignment failed: {e}")
