"""VibeVoice Studio — Whisper Adapter (offline, PyTorch).

Supports Whisper Large V3 Turbo. Uses the transformers pipeline API.

WHISPER-SPECIFIC OPTIONS (from AsrTranscribeOptions):
  - task: "transcribe" or "translate"
  - language: language code ("auto" = auto-detect)
  - beam_size, temperature, chunk_length_s, batch_size
  - word_timestamps, condition_on_prev_tokens
  - compression_ratio_threshold, no_speech_threshold, logprob_threshold
  - max_new_tokens

POLICY: get_device() NEVER returns "cpu" — models run on GPU or the app fails.
"""
from __future__ import annotations
import asyncio
from typing import Callable, Optional

from ..types import (
    AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrSegment, AsrTranscribeOptions, AsrTranscribeResult,
)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


class WhisperAdapter(AsrAdapter):
    """Offline adapter for OpenAI Whisper models."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._pipeline = None
        self._model = None
        self._processor = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta:
        return self._meta

    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "openai/whisper-large-v3-turbo"

    def get_state(self) -> AsrAdapterState:
        return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        try:
            self._state = AsrAdapterState.DOWNLOADING
            if on_progress:
                on_progress(AsrLoadStage(0, 3, "Downloading model weights", 0.0))
            await download_model(self.hf_repo_id)
            if on_progress:
                on_progress(AsrLoadStage(0, 3, "Downloading model weights", 100.0))
                on_progress(AsrLoadStage(1, 3, "Loading pipeline", 0.0))
            self._state = AsrAdapterState.LOADING
            await asyncio.to_thread(self._load_pipeline)
            if on_progress:
                on_progress(AsrLoadStage(2, 3, "Ready", 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_pipeline(self) -> None:
        import torch  # type: ignore
        from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore

        device = get_device()  # Always "cuda" or raises — never "cpu"
        cache_dir = str(get_model_path(self.hf_repo_id))
        dtype = torch.float16  # GPU always available

        # Load model and processor SEPARATELY (no cache_dir leak to generate)
        try:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.hf_repo_id, dtype=dtype, low_cpu_mem_usage=True,
                cache_dir=cache_dir)
        except TypeError:
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.hf_repo_id, torch_dtype=dtype, low_cpu_mem_usage=True,
                cache_dir=cache_dir)
        self._model = self._model.to(device)

        self._processor = AutoProcessor.from_pretrained(
            self.hf_repo_id, cache_dir=cache_dir)

        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=self._model,
            tokenizer=self._processor.tokenizer,
            feature_extractor=self._processor.feature_extractor,
            device=device,
        )
        self._device = device

    async def unload(self) -> None:
        self._pipeline = None
        self._model = None
        self._processor = None
        self._device = None
        import gc, torch  # type: ignore
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("Whisper adapter is not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        import librosa, torch  # type: ignore

        audio, sr = librosa.load(audio_path, sr=16000)

        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        # Build pipeline kwargs from Whisper-specific options
        kwargs = {}
        if options.word_timestamps:
            kwargs["return_timestamps"] = "word"
        else:
            kwargs["return_timestamps"] = True
        if options.chunk_length_s and options.chunk_length_s > 0:
            kwargs["chunk_length_s"] = options.chunk_length_s
        if options.batch_size and options.batch_size > 1:
            kwargs["batch_size"] = options.batch_size

        # CRITICAL: language must be passed DIRECTLY to the pipeline call
        # (not in generate_kwargs), and must be the FULL LANGUAGE NAME
        # (e.g. "hungarian"), not the ISO code (e.g. "hu").
        # The HuggingFace Whisper pipeline expects the language name.
        _LANG_CODE_TO_NAME = {
            "en": "english", "zh": "chinese", "es": "spanish", "fr": "french",
            "de": "german", "ja": "japanese", "ko": "korean", "ru": "russian",
            "ar": "arabic", "hi": "hindi", "pt": "portuguese", "it": "italian",
            "hu": "hungarian", "nl": "dutch", "pl": "polish", "cs": "czech",
            "sk": "slovak", "ro": "romanian", "el": "greek", "sv": "swedish",
            "da": "danish", "fi": "finnish", "no": "norwegian", "tr": "turkish",
            "uk": "ukrainian", "vi": "vietnamese", "th": "thai",
            "id": "indonesian", "ms": "malay", "tl": "filipino",
            "fa": "persian", "he": "hebrew", "ca": "catalan", "et": "estonian",
            "bg": "bulgarian", "is": "icelandic", "sl": "slovenian",
            "lt": "lithuanian", "sw": "swahili", "lv": "latvian", "hr": "croatian",
            "ne": "nepali", "sr": "serbian", "yi": "yiddish", "ur": "urdu",
            "mn": "mongolian", "hy": "armenian", "jv": "javanese", "af": "afrikaans",
            "yue": "cantonese", "fil": "filipino", "mk": "macedonian", "mt": "maltese",
            "ga": "irish", "ta": "tamil", "bn": "bengali", "az": "azerbaijani",
            "kn": "kannada", "te": "telugu", "ml": "malayalam", "la": "latin",
            "mi": "maori", "cy": "welsh", "be": "belarusian", "tg": "tajik",
            "sd": "sindhi", "gu": "gujarati", "am": "amharic", "lo": "lao",
            "uz": "uzbek", "fo": "faroese", "ht": "haitian creole",
            "ps": "pashto", "tk": "turkmen", "nn": "nynorsk", "sa": "sanskrit",
            "lb": "luxembourgish", "my": "myanmar", "bo": "tibetan",
            "mg": "malagasy", "as": "assamese", "tt": "tatar", "haw": "hawaiian",
            "ln": "lingala", "ha": "hausa", "ba": "bashkir", "jw": "javanese",
            "su": "sundanese", "km": "khmer", "sn": "shona", "yo": "yoruba",
            "so": "somali", "oc": "occitan", "ka": "georgian", "sq": "albanian",
            "gl": "galician", "mr": "marathi", "pa": "punjabi", "si": "sinhala",
        }
        if options.language and options.language != "auto":
            lang_name = _LANG_CODE_TO_NAME.get(options.language.lower(), options.language)
            kwargs["language"] = lang_name

        # Build generate_kwargs
        # CRITICAL: max_new_tokens must be < 448 (Whisper's max_target_positions).
        # The combined length of decoder_input_ids + max_new_tokens must not
        # exceed 448. Use 400 as a safe default to leave room for prompt tokens.
        safe_max_new_tokens = min(options.max_new_tokens, 400)

        # Parse temperature: stored as comma-separated string in options,
        # Whisper expects a tuple of floats for temperature fallback.
        temp = options.temperature
        if isinstance(temp, str):
            try:
                temp = tuple(float(t.strip()) for t in temp.split(",") if t.strip())
            except ValueError:
                temp = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

        generate_kwargs = {
            "max_new_tokens": safe_max_new_tokens,
            "num_beams": options.beam_size,
            "condition_on_prev_tokens": options.condition_on_prev_tokens,
            "compression_ratio_threshold": options.compression_ratio_threshold,
            "temperature": temp,
            "logprob_threshold": options.logprob_threshold,
            "no_speech_threshold": options.no_speech_threshold,
        }
        # task goes in generate_kwargs (not the pipeline call)
        if options.task and options.task in ("transcribe", "translate"):
            generate_kwargs["task"] = options.task
        kwargs["generate_kwargs"] = generate_kwargs

        result = self._pipeline(audio, **kwargs)

        segments = []
        for chunk in result.get("chunks", []):
            ts = chunk.get("timestamp", (None, None))
            start = ts[0] if ts[0] is not None else 0
            end = ts[1] if ts[1] is not None else 0
            text = chunk.get("text", "").strip()
            if text:
                segments.append(AsrSegment(start=start, end=end, text=text))

        return AsrTranscribeResult(
            text=result["text"].strip(),
            segments=segments,
            language=result.get("language"),
        )
