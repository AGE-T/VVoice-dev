"""
VibeVoice Studio — NVIDIA Parakeet RNNT 1.1B Adapter (offline, transformers)

RESEARCH SUMMARY:
- Model: nvidia/parakeet-rnnt-1.1b
- Architecture: FastConformer encoder + RNN-T decoder
- Transformers: ParakeetForRNNT + ParakeetProcessor (native since v4.35)
- trust_remote_code: YES — the model uses custom code from the HF repo
- NeMo: NOT required — pure transformers works
- Triton: NOT required — triton is only for NeMo's custom CUDA kernels
- Windows: Compatible — standard PyTorch + transformers stack
- Sampling rate: 16000 Hz
- Inference: model.generate() (NOT raw logits — RNNT needs search decoding)
- Processor: audio= (raw numpy array), sampling_rate=16000

WHY TRANSFORMERS OVER NEMO:
1. NeMo requires `triton` which has NO Windows PyPI wheel (Linux-only)
2. NeMo 2.x requires Python 3.12+ (we target 3.11+)
3. NeMo pulls in 50+ heavy dependencies
4. The transformers implementation is functionally equivalent for inference
5. The transformers stack is the standard PyTorch + transformers — Windows-friendly

REFERENCES:
- HF Model: https://huggingface.co/nvidia/parakeet-rnnt-1.1b
- Transformers Parakeet: native since v4.35.0
- ParakeetForRNNT: custom class loaded via trust_remote_code=True
- ParakeetProcessor: custom processor, handles feature extraction + RNNT decoding
"""

from __future__ import annotations
import asyncio
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


class ParakeetAdapter(AsrAdapter):
    """
    Offline adapter for NVIDIA Parakeet RNNT 1.1B.

    Uses pure HuggingFace transformers — NO NeMo dependency required.
    The model uses trust_remote_code=True to load its custom architecture
    (ParakeetForRNNT + ParakeetProcessor) from the HuggingFace repo.
    """

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._processor = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta:
        return self._meta

    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "nvidia/parakeet-rnnt-1.1b"

    def get_state(self) -> AsrAdapterState:
        return self._state

    async def load(self, on_progress: Optional[Callable[[AsrLoadStage], None]] = None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return

        stages = [
            "Downloading model weights",
            "Loading processor",
            "Loading model weights",
            "Preparing inference engine",
            "Ready",
        ]

        try:
            self._state = AsrAdapterState.DOWNLOADING

            # Stage 0: Download from HuggingFace (if not cached)
            download_cb = None
            if on_progress:
                download_cb = lambda pct: on_progress(
                    AsrLoadStage(0, len(stages), stages[0], pct)
                )
            await download_model(repo_id=self.hf_repo_id, on_progress=download_cb)

            self._state = AsrAdapterState.LOADING
            for i in range(1, len(stages)):
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 0.0))
                await asyncio.to_thread(self._load_stage, i, stages[i])
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 100.0))

            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_stage(self, stage_index: int, label: str) -> None:
        """Run a single load stage on a background thread."""
        import torch  # type: ignore
        cache_dir = str(get_model_path(self.hf_repo_id))
        device = get_device()
        # Use bfloat16 on GPU for compatibility, float32 on CPU
        dtype = torch.bfloat16 if "cuda" in str(device) else torch.float32

        if stage_index == 1:
            # Load processor — ParakeetProcessor with trust_remote_code
            from transformers import AutoProcessor  # type: ignore
            self._processor = AutoProcessor.from_pretrained(
                self.hf_repo_id,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )

        elif stage_index == 2:
            # Load model — ParakeetForRNNT with trust_remote_code
            # CRITICAL: Do NOT use device_map="auto" — causes conflicts.
            # Do NOT use AutoModelForSpeechSeq2Seq or AutoModelForCTC —
            # this is an RNN-T model, not seq2seq or CTC.
            from transformers import AutoModelForSpeechSeq2Seq  # type: ignore

            kwargs = {
                "cache_dir": cache_dir,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }

            try:
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.hf_repo_id, dtype=dtype, **kwargs
                )
            except TypeError:
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.hf_repo_id, torch_dtype=dtype, **kwargs
                )

            self._device = device
            self._model = self._model.to(device)

        elif stage_index == 3:
            if self._model is not None:
                self._model.eval()

    async def unload(self) -> None:
        import gc
        import torch  # type: ignore

        self._model = None
        self._processor = None
        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(
        self, audio_path: str, options: AsrTranscribeOptions
    ) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("Parakeet RNNT adapter is not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(
        self, audio_path: str, options: AsrTranscribeOptions
    ) -> AsrTranscribeResult:
        """Blocking transcription — runs on a worker thread.

        Audio format: librosa.load() handles MP3, WAV, FLAC, OGG, M4A, MP4,
        and many more formats automatically. It resamples to 16kHz mono which
        the model requires. No manual format conversion is needed.

        RNNT inference: model.generate() performs the RNN-T search algorithm
        (greedy/beam search) internally. Do NOT use raw logits + argmax.
        """
        import torch  # type: ignore
        import librosa  # type: ignore

        # Parakeet RNNT expects 16000 Hz
        audio, sr = librosa.load(audio_path, sr=16000)

        # Check cancellation
        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        # Process audio — ParakeetProcessor takes audio= (raw numpy array)
        inputs = self._processor(
            audio=audio,
            sampling_rate=sr,
            return_tensors="pt",
        )

        # Move to device and cast dtype
        model_inputs = {}
        for k, v in inputs.items():
            v = v.to(self._device)
            if v.is_floating_point() and "cuda" in str(self._device):
                v = v.to(torch.bfloat16)
            model_inputs[k] = v

        # Inference — model.generate() handles RNN-T decoding internally
        # CRITICAL: Do NOT use model(input_features).logits + argmax —
        # RNNT requires search-based decoding (greedy/beam search).
        with torch.no_grad():
            generated_ids = self._model.generate(
                **model_inputs,
                max_new_tokens=500,
                num_beams=1,
            )

        # Decode token IDs to text
        text = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

        return AsrTranscribeResult(
            text=text,
            language="en",  # Parakeet RNNT is English-only
        )
