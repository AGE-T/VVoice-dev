"""VibeVoice Studio — Microsoft VibeVoice-ASR-HF Adapter (offline, transformers native).

Model: microsoft/VibeVoice-ASR-HF (official) + Dubedo/VibeVoice-ASR-HF-NF4 (NF4 quantized)
Architecture: Unified speech-to-text with diarization + timestamps
Class: VibeVoiceAsrForConditionalGeneration + AutoProcessor (NATIVE transformers, NO trust_remote_code!)
Sampling rate: 24000 Hz (NOT 16000!)
Languages: 50+ including Hungarian (hu)

CRITICAL FEATURES:
- 60-minute single-pass audio (no chunking needed!)
- Built-in speaker diarization (Speaker 0, 1, etc.)
- Built-in timestamps (Start, End in seconds)
- Hotwords via prompt= parameter
- processor.apply_transcription_request(audio=...) — unique API
- processor.decode(generated_ids, return_format="parsed") — speaker + timestamps
- processor.decode(generated_ids, return_format="transcription_only") — plain text

NF4 (Dubedo/VibeVoice-ASR-HF-NF4): quantization_config is embedded in the model,
so we just use device_map="auto" + torch_dtype=torch.bfloat16 (NO load_in_4bit flag).

POLICY: get_device() NEVER returns "cpu" — models run on GPU or the app fails.
"""
from __future__ import annotations
import asyncio, subprocess, sys, shutil
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrSegment, AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device, is_blackwell_gpu, get_gpu_name


class VibeVoiceAdapter(AsrAdapter):
    """Offline adapter for Microsoft VibeVoice-ASR-HF (native transformers API)."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._processor = None
        self._device = None

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "microsoft/VibeVoice-ASR-HF"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
        is_bitsandbytes = "bitsandbytes" in self._meta.quantization.lower()
        stages = ["Downloading", "Loading processor", "Loading model", "Ready"]
        try:
            self._state = AsrAdapterState.DOWNLOADING
            download_cb = None
            if on_progress:
                download_cb = lambda pct: on_progress(AsrLoadStage(0, len(stages), stages[0], pct))
            await download_model(repo_id=self.hf_repo_id, on_progress=download_cb)

            self._state = AsrAdapterState.LOADING
            for i in range(1, len(stages)):
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 0.0))
                await asyncio.to_thread(self._load_stage, i, is_bitsandbytes)
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 100.0))
            self._state = AsrAdapterState.READY
        except Exception:
            self._state = AsrAdapterState.ERROR
            raise

    def _load_stage(self, stage_index: int, is_bitsandbytes: bool) -> None:
        import torch  # type: ignore
        cache_dir = str(get_model_path(self.hf_repo_id))
        # get_device() returns "cuda" or raises — NEVER "cpu"
        device = get_device()

        if stage_index == 1:
            # Ensure sentencepiece/tiktoken are installed
            for pkg in ["sentencepiece", "tiktoken"]:
                try:
                    __import__(pkg)
                except ImportError:
                    subprocess.run([sys.executable, "-m", "pip", "install", pkg,
                                   "--only-binary", ":all:"], capture_output=True)
                    try:
                        __import__(pkg)
                    except ImportError:
                        subprocess.run([sys.executable, "-m", "pip", "install", pkg],
                                       capture_output=True)

            from transformers import AutoProcessor  # type: ignore
            self._processor = AutoProcessor.from_pretrained(
                self.hf_repo_id, cache_dir=cache_dir)

        elif stage_index == 2:
            try:
                from transformers import VibeVoiceAsrForConditionalGeneration  # type: ignore
                model_cls = VibeVoiceAsrForConditionalGeneration
            except ImportError:
                from transformers import AutoModelForSpeechSeq2Seq  # type: ignore
                model_cls = AutoModelForSpeechSeq2Seq

            if is_bitsandbytes:
                # NF4 (Dubedo/VibeVoice-ASR-HF-NF4): quantization_config is embedded
                # in the model config. Per the README, just use:
                #   device_map="auto", torch_dtype=torch.bfloat16
                # NO load_in_4bit flag — it conflicts with the pre-baked config.
                is_nf4 = "nf4" in self._meta.quantization.lower()
                if is_nf4:
                    dtype = torch.bfloat16
                    kwargs = {
                        "cache_dir": cache_dir,
                        "low_cpu_mem_usage": True,
                        "device_map": "auto",
                        "torch_dtype": dtype,
                    }
                else:
                    # Q8 (8-bit bitsandbytes): NOT pre-quantized, needs load_in_8bit
                    dtype = torch.float16
                    kwargs = {
                        "cache_dir": cache_dir,
                        "low_cpu_mem_usage": True,
                        "device_map": "auto",
                        "torch_dtype": dtype,
                        "load_in_8bit": True,
                    }
                self._verify_bitsandbytes_for_gpu()
            else:
                # Full precision (microsoft/VibeVoice-ASR-HF) or EETQ INT8
                is_eetq = "eetq" in self._meta.quantization.lower()
                if is_eetq:
                    dtype = torch.float32
                else:
                    dtype = torch.bfloat16
                kwargs = {
                    "cache_dir": cache_dir,
                    "low_cpu_mem_usage": True,
                }

            try:
                self._model = model_cls.from_pretrained(
                    self._meta.hf_repo_id, dtype=dtype, **kwargs)
            except TypeError:
                self._model = model_cls.from_pretrained(
                    self._meta.hf_repo_id, torch_dtype=dtype, **kwargs)

            if not is_bitsandbytes:
                self._model = self._model.to(device)
            else:
                # CRITICAL: For bitsandbytes NF4/Q8 models with device_map="auto",
                # the quantized layers (LinearFP4/Linear8bit) may not be properly
                # initialized on GPU. Explicitly call .cuda() / .to(device) to
                # ensure all layers are on the GPU. Without this, inference fails
                # with "FP4 quantization state not initialized" error.
                try:
                    self._model = self._model.to(device)
                except Exception:
                    try:
                        self._model = self._model.cuda()
                    except Exception:
                        pass  # device_map="auto" already placed it
            self._model.eval()
            self._device = device

    def _verify_bitsandbytes_for_gpu(self) -> None:
        """Ensure bitsandbytes is installed and new enough for Blackwell GPUs."""
        gpu_name = get_gpu_name()
        if not gpu_name:
            return
        needs_blackwell = is_blackwell_gpu(gpu_name)

        try:
            import bitsandbytes as bnb  # type: ignore
        except ImportError:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "bitsandbytes",
                 "--only-binary", ":all:"], capture_output=True)
            try:
                import bitsandbytes as bnb  # type: ignore
            except ImportError:
                raise RuntimeError(
                    "bitsandbytes is required for this quantized model but "
                    "could not be installed."
                )

        if needs_blackwell:
            try:
                version = tuple(int(p) for p in bnb.__version__.split(".")[:3])
            except Exception:
                version = (0, 0, 0)
            if version < (0, 45, 0):
                raise RuntimeError(
                    f"Your GPU '{gpu_name}' (Blackwell, sm_120) requires "
                    f"bitsandbytes >= 0.45.0, but version {bnb.__version__} is installed.\n"
                    f"Restart the app — the correct version will be auto-installed."
                )

    async def unload(self) -> None:
        import gc, torch  # type: ignore
        self._model = None; self._processor = None; self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("VibeVoice adapter is not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path, options) -> AsrTranscribeResult:
        import torch  # type: ignore

        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        is_bitsandbytes = "bitsandbytes" in self._meta.quantization.lower()

        # CRITICAL: VibeVoice-ASR uses a UNIQUE API:
        # processor.apply_transcription_request(audio=..., prompt=...)
        request_kwargs = {"audio": audio_path}
        if options.hotwords and options.hotwords.strip():
            request_kwargs["prompt"] = options.hotwords.strip()

        inputs = self._processor.apply_transcription_request(**request_kwargs)

        # Move to device + cast dtype to match model
        try:
            model_dtype = next(self._model.parameters()).dtype
        except StopIteration:
            model_dtype = torch.float32
        model_device = self._model.device if is_bitsandbytes else self._device
        inputs = inputs.to(model_device, model_dtype)

        # VRAM-aware tokenizer_chunk_size
        generate_kwargs = {}
        try:
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024**3)
                if vram_gb <= 8:
                    generate_kwargs["tokenizer_chunk_size"] = 320000
                elif vram_gb <= 12:
                    generate_kwargs["tokenizer_chunk_size"] = 640000
                elif vram_gb <= 16:
                    generate_kwargs["tokenizer_chunk_size"] = 960000
        except Exception:
            pass

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output_ids = self._model.generate(**inputs, **generate_kwargs)

        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]

        # If diarization is OFF, use transcription_only (plain text, no speakers)
        segments = []
        text = ""
        language = options.language if options.language != "auto" else None
        want_diarization = options.diarization

        if want_diarization:
            try:
                parsed = self._processor.decode(generated_ids, return_format="parsed")[0]
                if isinstance(parsed, list):
                    for seg in parsed:
                        segments.append({
                            "start": float(seg.get("Start", 0)),
                            "end": float(seg.get("End", 0)),
                            "text": seg.get("Content", "").strip(),
                            "speaker": f"Speaker {seg.get('Speaker', 0)}" if "Speaker" in seg else None,
                        })
                        text += seg.get("Content", "").strip() + " "
                    text = text.strip()
            except Exception:
                pass

        if not text:
            try:
                text = self._processor.decode(
                    generated_ids, return_format="transcription_only")[0]
            except (TypeError, ValueError):
                try:
                    text = self._processor.batch_decode(
                        generated_ids, skip_special_tokens=True)[0]
                except Exception:
                    text = self._processor.decode(generated_ids[0])
                text = text.strip()

        return AsrTranscribeResult(
            text=text,
            language=language,
            segments=segments if segments else [],
        )
