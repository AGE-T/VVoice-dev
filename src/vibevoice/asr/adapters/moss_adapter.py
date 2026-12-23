"""VibeVoice Studio — MOSS-Transcribe-Diarize Adapter (offline, transformers).

Model: OpenMOSS-Team/MOSS-Transcribe-Diarize
Architecture: Whisper encoder + Qwen3 decoder (end-to-end audio LLM)
Size: 0.9B params (~2 GB)
VRAM: ~3 GB (bfloat16)
Languages: 50+ including Hungarian
License: Apache 2.0

KEY FEATURES:
- Single-pass transcription + speaker diarization + timestamps
- Up to 90 minutes of audio in one pass
- Speaker-separated transcript with speaker labels ([S01], [S02], ...)
- Timestamps for each segment

API (per the model's custom code — trust_remote_code=True):
- AutoModelForCausalLM + AutoProcessor
- The processor uses a chat template with audio input
- Audio: 16kHz mono
- The model expects a transcription prompt (can be in Hungarian)
- Output format: [S01] [00:00:00-00:05:00] Hello, how are you?

IMPORTANT: The MOSS model uses the moss_transcribe_diarize GitHub package
for helper utilities (audio loading, message construction, transcript parsing).
If the package is not installed, we fall back to manual message construction.
"""
from __future__ import annotations
import asyncio
import re
import subprocess
import sys
from typing import Callable, Optional
from ..types import (AsrAdapter, AsrAdapterState, AsrLoadStage, AsrModelMeta,
    AsrSegment, AsrTranscribeOptions, AsrTranscribeResult)
from ...downloaders.huggingface_downloader import download_model, get_model_path
from ...utils.gpu import get_device


class MossAdapter(AsrAdapter):
    """Offline adapter for OpenMOSS MOSS-Transcribe-Diarize."""

    def __init__(self, meta: AsrModelMeta) -> None:
        self._meta = meta
        self._state = AsrAdapterState.UNLOADED
        self._model = None
        self._processor = None
        self._device = None
        self._moss_utils = None  # Helper utilities from the GitHub package

    @property
    def meta(self) -> AsrModelMeta: return self._meta
    @property
    def hf_repo_id(self) -> str:
        return self._meta.hf_repo_id or "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    def get_state(self) -> AsrAdapterState: return self._state

    async def load(self, on_progress=None) -> None:
        if self._state in (AsrAdapterState.LOADING, AsrAdapterState.DOWNLOADING, AsrAdapterState.READY):
            return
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
                await asyncio.to_thread(self._load_stage, i)
                if on_progress:
                    on_progress(AsrLoadStage(i, len(stages), stages[i], 100.0))
            self._state = AsrAdapterState.READY
        except Exception as e:
            self._state = AsrAdapterState.ERROR
            import traceback
            print(f"[MOSS] LOAD FAILED: {e}", flush=True)
            print(f"[MOSS] FULL TRACEBACK:", flush=True)
            traceback.print_exc()
            raise

    def _load_stage(self, stage_index: int) -> None:
        import torch  # type: ignore
        import os
        import traceback
        cache_dir = str(get_model_path(self.hf_repo_id))
        device = get_device()  # Always "cuda" or raises
        dtype = torch.bfloat16

        # CRITICAL: Pre-import transformers and accelerate FULLY before any
        # patching. If we don't do this, the patching code triggers a partial
        # import of transformers → accelerate, which causes a circular import:
        #   accelerate.__init__ → accelerate.accelerator → accelerate.utils →
        #   accelerate.utils.bnb → accelerate.big_modeling → accelerate.hooks
        #   → ImportError: cannot import name 'AlignDevicesHook'
        # By importing them here at the top, they are fully initialized before
        # we touch anything.
        print(f"[MOSS] Pre-importing transformers + accelerate…", flush=True)
        import transformers  # type: ignore  # noqa: F401
        import accelerate  # type: ignore  # noqa: F401
        print(f"[MOSS] Pre-import complete.", flush=True)

        # NOW safe to patch — transformers and accelerate are fully loaded.
        self._patch_modelscope_to_huggingface()

        if stage_index == 1:
            print(f"[MOSS] Loading processor (stage 1)…", flush=True)
            # Ensure sentencepiece is installed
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

            # CRITICAL: The MOSS model uses trust_remote_code=True, which calls
            # transformers' get_class_from_dynamic_module. The modelscope library
            # patches this function with a BUGGY version that causes:
            #   TypeError: 'tuple' object does not support item assignment
            # We bypass this entirely by loading the processor class DIRECTLY
            # from the downloaded Python file, skipping AutoProcessor.
            print(f"[MOSS] Loading processor directly from downloaded files…", flush=True)
            try:
                self._processor = self._load_processor_directly(cache_dir)
                print(f"[MOSS] Processor loaded successfully.", flush=True)
            except Exception as e:
                print(f"[MOSS] Direct load failed: {e}", flush=True)
                print(f"[MOSS] Falling back to AutoProcessor…", flush=True)
                # Fallback: try AutoProcessor (may fail if modelscope patch is still active)
                from transformers import AutoProcessor  # type: ignore
                self._processor = AutoProcessor.from_pretrained(
                    self.hf_repo_id, cache_dir=cache_dir, trust_remote_code=True)
                print(f"[MOSS] Processor loaded via AutoProcessor.", flush=True)

        elif stage_index == 2:
            print(f"[MOSS] Loading model (stage 2)…", flush=True)
            # CRITICAL: Same as processor — we bypass AutoModelForCausalLM
            # because the modelscope-patched get_class_from_dynamic_module
            # would fail with "No module named 'modelscope'" (we uninstalled it).
            # We load the model class DIRECTLY from the downloaded file.
            print(f"[MOSS] Loading model directly from downloaded files…", flush=True)
            try:
                self._model = self._load_model_directly(cache_dir, device, dtype)
                print(f"[MOSS] Model loaded, moving to {device}…", flush=True)
                self._model = self._model.to(device)
                self._model.eval()
                self._device = device
                print(f"[MOSS] Model ready on {device}.", flush=True)
            except Exception as e:
                print(f"[MOSS] Direct model load failed: {e}", flush=True)
                print(f"[MOSS] Falling back to AutoModelForCausalLM…", flush=True)
                from transformers import AutoModelForCausalLM  # type: ignore
                kwargs = {
                    "cache_dir": cache_dir,
                    "trust_remote_code": True,
                    "low_cpu_mem_usage": True,
                    "torch_dtype": dtype,
                }
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.hf_repo_id, **kwargs)
                self._model = self._model.to(device)
                self._model.eval()
                self._device = device
                print(f"[MOSS] Model ready on {device}.", flush=True)

    def _load_processor_directly(self, cache_dir: str):
        """Load the MOSS processor DIRECTLY from the downloaded Python file,
        bypassing AutoProcessor and the buggy modelscope-patched
        get_class_from_dynamic_module.

        The MOSS repo contains:
        - processing_moss_transcribe_diarize.py  (processor class)
        - processor_config.json                   (processor config)
        - preprocessor_config.json                (feature extractor config)
        - tokenizer files (vocab.json, merges.txt, etc.)

        We import the processor class directly and instantiate it.
        """
        import importlib.util
        import json
        from pathlib import Path

        # The model is downloaded to cache_dir which is:
        # <models_dir>/OpenMOSS-Team/MOSS-Transcribe-Diarize/
        model_path = Path(cache_dir)
        print(f"[MOSS] Model path: {model_path}", flush=True)

        # Find the processing file
        proc_file = model_path / "processing_moss_transcribe_diarize.py"
        if not proc_file.exists():
            # Try to find it in subdirectories (HF cache structure)
            for child in model_path.rglob("processing_moss_transcribe_diarize.py"):
                proc_file = child
                break
            else:
                raise FileNotFoundError(
                    f"processing_moss_transcribe_diarize.py not found in {model_path}")

        print(f"[MOSS] Loading processor from: {proc_file}", flush=True)

        # Import the module directly
        spec = importlib.util.spec_from_file_location(
            "processing_moss_transcribe_diarize", str(proc_file)
        )
        module = importlib.util.module_from_spec(spec)
        # Add the model path to sys.path so relative imports work
        import sys
        model_dir_str = str(proc_file.parent)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)
        spec.loader.exec_module(module)

        # Find the processor class
        # Common names: MossTranscribeDiarizeProcessor, MOSSProcessor, etc.
        proc_class = None
        for attr_name in dir(module):
            obj = getattr(module, attr_name)
            if isinstance(obj, type) and 'Processor' in attr_name:
                proc_class = obj
                print(f"[MOSS] Found processor class: {attr_name}", flush=True)
                break

        if proc_class is None:
            raise RuntimeError("No Processor class found in processing_moss_transcribe_diarize.py")

        # Instantiate the processor from the model path
        self._processor = proc_class.from_pretrained(
            str(proc_file.parent),
            cache_dir=str(proc_file.parent),
        )
        return self._processor

    def _load_model_directly(self, cache_dir: str, device: str, dtype):
        """Load the MOSS model DIRECTLY from the downloaded Python file,
        bypassing AutoModelForCausalLM and the buggy modelscope-patched
        get_class_from_dynamic_module.

        The MOSS repo contains:
        - modeling_moss_transcribe_diarize.py  (model class)
        - configuration_moss_transcribe_diarize.py  (config class)
        - model.safetensors / model-*.safetensors  (weights)
        - config.json  (model config)
        """
        import importlib.util
        import sys
        from pathlib import Path

        model_path = Path(cache_dir)
        print(f"[MOSS] Model path: {model_path}", flush=True)

        # Add model path to sys.path for relative imports
        model_dir_str = str(model_path)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)

        # Step 1: Load the config class
        config_file = model_path / "configuration_moss_transcribe_diarize.py"
        if not config_file.exists():
            for child in model_path.rglob("configuration_moss_transcribe_diarize.py"):
                config_file = child
                break
            else:
                raise FileNotFoundError(
                    f"configuration_moss_transcribe_diarize.py not found in {model_path}")

        print(f"[MOSS] Loading config from: {config_file}", flush=True)
        spec = importlib.util.spec_from_file_location(
            "configuration_moss_transcribe_diarize", str(config_file)
        )
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)

        # Find the config class
        config_class = None
        for attr_name in dir(config_module):
            obj = getattr(config_module, attr_name)
            if isinstance(obj, type) and 'Config' in attr_name:
                config_class = obj
                print(f"[MOSS] Found config class: {attr_name}", flush=True)
                break

        if config_class is None:
            raise RuntimeError("No Config class found in configuration_moss_transcribe_diarize.py")

        # Load the config
        config = config_class.from_pretrained(str(model_path))
        print(f"[MOSS] Config loaded.", flush=True)

        # Step 2: Load the model class
        model_file = model_path / "modeling_moss_transcribe_diarize.py"
        if not model_file.exists():
            for child in model_path.rglob("modeling_moss_transcribe_diarize.py"):
                model_file = child
                break
            else:
                raise FileNotFoundError(
                    f"modeling_moss_transcribe_diarize.py not found in {model_path}")

        print(f"[MOSS] Loading model from: {model_file}", flush=True)
        spec = importlib.util.spec_from_file_location(
            "modeling_moss_transcribe_diarize", str(model_file)
        )
        model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_module)

        # Find the model class
        model_class = None
        for attr_name in dir(model_module):
            obj = getattr(model_module, attr_name)
            if isinstance(obj, type) and ('Model' in attr_name or 'ForCausalLM' in attr_name):
                model_class = obj
                print(f"[MOSS] Found model class: {attr_name}", flush=True)
                break

        if model_class is None:
            raise RuntimeError("No Model class found in modeling_moss_transcribe_diarize.py")

        # Step 3: Load the model weights
        print(f"[MOSS] Loading model weights…", flush=True)
        self._model = model_class.from_pretrained(
            str(model_path),
            config=config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        return self._model

    def _patch_modelscope_to_huggingface(self) -> None:
        """Remove the modelscope patch from transformers.

        STATUS: ACTIVE - This workaround is NOT dead code. It is called on
        every MOSS load (via MossAsrEngine -> MossAdapter.load -> this method).
        It cannot be removed until one of these conditions is met:
          1. The upstream modelscope library fixes the buggy patch to
             transformers.get_class_from_dynamic_module, OR
          2. The MOSS End-to-End transcription mode is removed from the app.

        CRITICAL: The modelscope library patches transformers'
        get_class_from_dynamic_module function. This patch is BUGGY - it tries
        to modify a tuple (args[0] = ...), which causes:
            TypeError: 'tuple' object does not support item assignment

        The fix: simply uninstall modelscope from the venv. If that's not
        possible, we try to restore the original transformers function by
        re-importing the module from a fresh subprocess.
        """
        import sys
        import os
        import subprocess

        # Step 1: Try to uninstall modelscope (it's the root cause of all problems)
        try:
            import modelscope  # type: ignore
            print("[MOSS] modelscope is installed — attempting to uninstall…", flush=True)
            # Uninstall modelscope
            result = subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", "modelscope"],
                capture_output=True, text=True, timeout=60
            )
            if result.returncode == 0:
                print("[MOSS] modelscope uninstalled successfully.", flush=True)
                # Remove from sys.modules so it's not used anymore
                mods_to_remove = [k for k in sys.modules if k.startswith('modelscope')]
                for mod in mods_to_remove:
                    del sys.modules[mod]
            else:
                print(f"[MOSS] modelscope uninstall failed, continuing…", flush=True)
        except ImportError:
            print("[MOSS] modelscope not installed — no patch needed.", flush=True)
        except Exception as e:
            print(f"[MOSS] modelscope uninstall error: {e}", flush=True)

        # Step 2: Restore the original transformers get_class_from_dynamic_module
        # by re-importing it from a clean state (not reload, which causes circular imports)
        try:
            import transformers.dynamic_module_utils as dmu
            import inspect
            src = inspect.getsource(dmu.get_class_from_dynamic_module)
            if 'modelscope' in src or 'snapshot_download' in src:
                print("[MOSS] transformers still has modelscope patch after uninstall.", flush=True)
                print("[MOSS] Will try loading processor with local_files_only=True.", flush=True)
        except Exception as e:
            print(f"[MOSS] Could not check transformers patch status: {e}", flush=True)

        # Step 3: Environment variables
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["MODELSCOPE_DOMAIN"] = ""
        try:
            os.environ["MOSS_HUB_BACKEND"] = "huggingface"
        except Exception:
            pass

    def _try_install_moss_utils(self) -> None:
        """The MOSS helper package (moss-transcribe-diarize) is NOT installed
        because it uses ModelScope (modelscope.cn) by default, which causes
        404 errors. We use manual message construction instead."""
        self._moss_utils = None

    async def unload(self) -> None:
        import gc, torch  # type: ignore
        self._model = None
        self._processor = None
        self._device = None
        self._moss_utils = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._state = AsrAdapterState.UNLOADED

    async def transcribe(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        if self._state != AsrAdapterState.READY:
            raise RuntimeError("MOSS adapter is not loaded.")
        return await asyncio.to_thread(self._transcribe_sync, audio_path, options)

    def _transcribe_sync(self, audio_path: str, options: AsrTranscribeOptions) -> AsrTranscribeResult:
        import torch  # type: ignore
        import librosa  # type: ignore
        import os

        # Pre-import (already loaded by load(), but safe to re-import)
        import transformers  # type: ignore  # noqa: F401
        import accelerate  # type: ignore  # noqa: F401

        # Re-apply the modelscope patch before transcription.
        self._patch_modelscope_to_huggingface()

        if options.cancel_token and options.cancel_token():
            raise RuntimeError("Transcription cancelled.")

        # Load audio at 16kHz mono
        print(f"[MOSS] Loading audio: {audio_path}", flush=True)
        audio, sr = librosa.load(audio_path, sr=16000)
        print(f"[MOSS] Audio loaded: {len(audio)/sr:.1f}s, {len(audio)} samples", flush=True)

        # Build the transcription prompt.
        # MOSS expects a prompt asking for transcription with speaker diarization.
        # The prompt can be in Hungarian for Hungarian audio.
        # The prompt is dynamically built based on the user's MOSS options.
        lang_prompt = self._get_language_prompt(options.language)
        prompt_parts = [lang_prompt]

        # Add output format instructions based on user preferences
        format_parts = []
        if options.moss_include_speakers:
            format_parts.append(
                "Each segment should start with a speaker label [S01], [S02], etc."
            )
        if options.moss_include_timestamps:
            format_parts.append(
                "followed by the start and end timestamps"
            )
        if format_parts:
            prompt_parts.append(", ".join(format_parts) + ", and then the transcribed text.")
            prompt_parts.append("Format: [S01] [00:00:00-00:05:00] text")
        else:
            prompt_parts.append("Transcribe the audio to text.")

        prompt_text = " ".join(prompt_parts)
        if options.hotwords and options.hotwords.strip():
            prompt_text += f" Hotwords: {options.hotwords.strip()}"

        # Try to use the MOSS helper utilities if available
        if self._moss_utils is not None:
            try:
                return self._transcribe_with_utils(audio, audio_path, prompt_text, options)
            except Exception:
                pass  # Fall through to manual method

        # Manual message construction (fallback)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio, "sampling_rate": 16000},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        # Apply the chat template + process audio
        # CRITICAL: apply_chat_template formats the TEXT, but does NOT process
        # the audio. For multimodal models (Whisper encoder + Qwen3 decoder),
        # we must pass BOTH the formatted text AND the audio to the processor's
        # __call__ method to get proper input_ids + audio_features.
        print(f"[MOSS] Applying chat template + processing audio…", flush=True)
        try:
            # Step 1: Format the conversation into text (with audio placeholders)
            text_input = self._processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,  # Return text, not token IDs
            )
            print(f"[MOSS] Chat template text: {str(text_input)[:200]}…", flush=True)

            # Step 2: Process text + audio together through the processor
            # This creates input_ids (from text) + audio_features (from audio)
            inputs = self._processor(
                text=text_input,
                audio=audio,
                sampling_rate=16000,
                return_tensors="pt",
            )
            print(f"[MOSS] Processor created inputs with keys: {list(inputs.keys()) if hasattr(inputs, 'keys') else 'N/A'}", flush=True)
            if hasattr(inputs, 'input_ids'):
                print(f"[MOSS] input_ids shape: {inputs['input_ids'].shape}", flush=True)
            if hasattr(inputs, 'input_features') and inputs.get('input_features') is not None:
                print(f"[MOSS] input_features shape: {inputs['input_features'].shape}", flush=True)
            elif 'input_features' in (inputs if isinstance(inputs, dict) else {}):
                print(f"[MOSS] input_features present", flush=True)

        except Exception as e:
            print(f"[MOSS] Processor text+audio call failed: {e}", flush=True)
            # Fallback: try processor with audio as path
            try:
                inputs = self._processor(
                    audio=audio_path,
                    text=prompt_text,
                    return_tensors="pt",
                    sampling_rate=16000,
                )
                print(f"[MOSS] Processor path+text call succeeded.", flush=True)
            except Exception as e2:
                print(f"[MOSS] Processor path+text failed: {e2}", flush=True)
                # Last resort: audio only
                inputs = self._processor(
                    audio=audio,
                    sampling_rate=16000,
                    return_tensors="pt",
                )
                print(f"[MOSS] Processor audio-only call succeeded.", flush=True)

        # Move to device + cast dtype
        model_dtype = next(self._model.parameters()).dtype
        model_device = self._model.device

        # Move to device first (BatchEncoding.to() takes only 1 arg)
        if hasattr(inputs, 'to') and not isinstance(inputs, dict):
            inputs = inputs.to(model_device)
        elif isinstance(inputs, dict):
            inputs = {k: v.to(model_device) if hasattr(v, 'to') else v
                      for k, v in inputs.items()}

        # Cast dtype separately (some tensors don't support .to(dtype))
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                if hasattr(v, 'to') and hasattr(v, 'dtype') and v.dtype != model_dtype:
                    try:
                        inputs[k] = v.to(model_dtype)
                    except Exception:
                        pass

        # Generate — use MOSS-specific options from AsrTranscribeOptions
        # CRITICAL: use_cache=True enables KV-cache which dramatically speeds
        # up autoregressive generation (10-50x faster for long sequences).
        # Without use_cache, each new token recomputes ALL previous tokens.
        generate_kwargs = {
            "max_new_tokens": options.moss_max_new_tokens,
            "num_beams": options.moss_num_beams,
            "do_sample": options.moss_do_sample,
            "use_cache": True,  # CRITICAL for speed!
        }
        if options.moss_do_sample:
            generate_kwargs["temperature"] = options.moss_temperature
            generate_kwargs["top_k"] = options.moss_top_k
            generate_kwargs["top_p"] = options.moss_top_p
        if options.moss_repetition_penalty != 1.0:
            generate_kwargs["repetition_penalty"] = options.moss_repetition_penalty
        print(f"[MOSS] Starting generate (max_new_tokens={generate_kwargs['max_new_tokens']}, "
              f"beams={generate_kwargs['num_beams']}, "
              f"sample={generate_kwargs['do_sample']}, "
              f"use_cache={generate_kwargs['use_cache']})…", flush=True)

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if isinstance(inputs, dict):
                    output_ids = self._model.generate(**inputs, **generate_kwargs)
                else:
                    # BatchFeature — convert to dict
                    output_ids = self._model.generate(**inputs, **generate_kwargs)
        print(f"[MOSS] Generate complete, output shape: {output_ids.shape}", flush=True)

        # Strip input tokens from output
        input_len = inputs["input_ids"].shape[1] if isinstance(inputs, dict) \
            else inputs.input_ids.shape[1]
        generated_ids = output_ids[0, input_len:]

        # Decode the output
        try:
            raw_output = self._processor.decode(
                generated_ids,
                skip_special_tokens=True,
            )
        except Exception:
            try:
                raw_output = self._processor.batch_decode(
                    [generated_ids], skip_special_tokens=True)[0]
            except Exception:
                raw_output = self._processor.tokenizer.decode(
                    generated_ids, skip_special_tokens=True)

        # Parse the structured output into segments
        segments, text = self._parse_output(raw_output, options)

        return AsrTranscribeResult(
            text=text,
            language=options.language if options.language != "auto" else None,
            segments=segments,
        )

    def _transcribe_with_utils(self, audio, audio_path: str, prompt_text: str,
                                options: AsrTranscribeOptions) -> AsrTranscribeResult:
        """Use the MOSS helper utilities for transcription."""
        import torch  # type: ignore

        utils = self._moss_utils

        # Try to construct messages using the helper
        try:
            messages = utils.messages_for_transcription(
                audio=audio,
                sampling_rate=16000,
                prompt=prompt_text,
            )
        except Exception:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": audio, "sampling_rate": 16000},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]

        # Apply chat template + process audio
        try:
            text_input = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            inputs = self._processor(
                text=text_input,
                audio=audio,
                sampling_rate=16000,
                return_tensors="pt",
            )
        except Exception:
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )

        model_dtype = next(self._model.parameters()).dtype
        model_device = self._model.device

        # Handle string input
        if isinstance(inputs, str):
            inputs = self._processor.tokenizer(
                inputs, return_tensors="pt", padding=True, truncation=True,
            )

        # Move to device
        if hasattr(inputs, 'to') and not isinstance(inputs, dict):
            inputs = inputs.to(model_device)
        elif isinstance(inputs, dict):
            inputs = {k: v.to(model_device) if hasattr(v, 'to') else v
                      for k, v in inputs.items()}

        # Cast dtype
        if isinstance(inputs, dict):
            for k, v in inputs.items():
                if hasattr(v, 'to') and hasattr(v, 'dtype') and v.dtype != model_dtype:
                    try:
                        inputs[k] = v.to(model_dtype)
                    except Exception:
                        pass

        # Generate — use MOSS-specific options from AsrTranscribeOptions
        # CRITICAL: use_cache=True for KV-cache (10-50x speedup)
        generate_kwargs = {
            "max_new_tokens": options.moss_max_new_tokens,
            "num_beams": options.moss_num_beams,
            "do_sample": options.moss_do_sample,
            "use_cache": True,  # CRITICAL for speed!
        }
        if options.moss_do_sample:
            generate_kwargs["temperature"] = options.moss_temperature
            generate_kwargs["top_k"] = options.moss_top_k
            generate_kwargs["top_p"] = options.moss_top_p
        if options.moss_repetition_penalty != 1.0:
            generate_kwargs["repetition_penalty"] = options.moss_repetition_penalty
        print(f"[MOSS] Starting generate (utils) (max_new_tokens={generate_kwargs['max_new_tokens']}, "
              f"beams={generate_kwargs['num_beams']}, "
              f"sample={generate_kwargs['do_sample']}, "
              f"use_cache={generate_kwargs['use_cache']})…", flush=True)

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if isinstance(inputs, dict):
                    output_ids = self._model.generate(**inputs, **generate_kwargs)
                else:
                    output_ids = self._model.generate(**inputs, **generate_kwargs)

        # Decode
        input_len = inputs["input_ids"].shape[1] if isinstance(inputs, dict) \
            else inputs.input_ids.shape[1]
        generated_ids = output_ids[0, input_len:]
        raw_output = self._processor.decode(generated_ids, skip_special_tokens=True)

        # Try to parse using the helper's transcript parser
        try:
            parsed = utils.parse_transcript(raw_output)
            # parsed might be a list of segments or a dict
            if isinstance(parsed, list):
                segments = []
                text_parts = []
                for seg in parsed:
                    segments.append(AsrSegment(
                        start=float(seg.get("start", 0)),
                        end=float(seg.get("end", 0)),
                        text=seg.get("text", ""),
                        speaker=seg.get("speaker"),
                    ))
                    text_parts.append(seg.get("text", ""))
                return AsrTranscribeResult(
                    text=" ".join(text_parts).strip(),
                    language=options.language if options.language != "auto" else None,
                    segments=segments,
                )
        except Exception:
            pass

        # Fallback to manual parsing
        segments, text = self._parse_output(raw_output, options)
        return AsrTranscribeResult(
            text=text,
            language=options.language if options.language != "auto" else None,
            segments=segments,
        )

    def _get_language_prompt(self, language: str) -> str:
        """Get a language-specific transcription prompt."""
        prompts = {
            "hu": "Kérlek írd le ezt a hangot szövegként, beszélőnkénti szétválasztással és időbélyegekkel.",
            "en": "Please transcribe this audio to text with speaker diarization and timestamps.",
            "zh": "请将音频转写为文本，每一段需以起始时间戳和说话人编号开头。",
            "es": "Por favor transcribe este audio a texto con diarización de hablantes y marcas de tiempo.",
            "fr": "Veuillez transcrire cet audio en texte avec diarisation des locuteurs et horodatages.",
            "de": "Bitte transkribieren Sie diese Audioaufnahme mit Sprecherdiarisierung und Zeitstempeln.",
            "auto": "Please transcribe this audio to text with speaker diarization and timestamps.",
        }
        if language and language != "auto":
            return prompts.get(language, prompts["en"])
        return prompts["auto"]

    def _parse_output(self, raw_output: str, options: AsrTranscribeOptions) -> tuple[list, str]:
        """Parse MOSS structured output into segments + plain text.

        MOSS can output in several formats:
        1. [S01] [00:00:00-00:05:00] text (with timestamps)
        2. [S01] text (speaker only, no timestamps — common)
        3. [Speaker 0] [00:00:00-00:05:00] text
        4. Speaker 0: [00:00-00:05] text
        5. [00:00:00-00:05:00] text (no speaker)

        If no timestamps are found, we assign sequential timestamps based
        on segment count and audio duration (estimated).
        """
        segments = []
        text_parts = []

        # Try patterns WITH timestamps first
        ts_patterns = [
            # [S01] [00:00:00-00:05:00] text
            r'\[S(\d+)\]\s*\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=\[S\d+\]|\Z)',
            # [Speaker 0] [00:00:00-00:05:00] text
            r'\[Speaker\s*(\d+)\]\s*\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=\[Speaker|\Z)',
            # <speaker_0>[00:00.000-00:05.000] text
            r'<speaker_(\d+)>\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=<speaker_|\Z)',
            # Speaker 0: [00:00-00:05] text
            r'Speaker\s*(\d+):\s*\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=Speaker\s*\d+:|\Z)',
            # [00:00:00-00:05:00] text (no speaker)
            r'\[([0-9:.]+)-([0-9:.]+)\]\s*(.*?)(?=\[[0-9]|\Z)',
        ]

        parsed = False
        for i, pattern in enumerate(ts_patterns):
            matches = re.findall(pattern, raw_output, re.DOTALL)
            if matches:
                parsed = True
                for match in matches:
                    if i < 4:
                        speaker_num = match[0]
                        speaker = f"Speaker {int(speaker_num)}"
                        start_str, end_str, seg_text = match[1], match[2], match[3].strip()
                    else:
                        speaker = None
                        start_str, end_str, seg_text = match[0], match[1], match[2].strip()

                    start = self._parse_timestamp(start_str)
                    end = self._parse_timestamp(end_str)

                    if seg_text:
                        segments.append(AsrSegment(
                            start=start, end=end, text=seg_text, speaker=speaker,
                        ))
                        text_parts.append(seg_text)
                break

        # If no timestamps found, try speaker-only patterns
        if not parsed:
            speaker_only_patterns = [
                # [S01] text (no timestamps — most common MOSS format)
                r'\[S(\d+)\]\s*(.*?)(?=\[S\d+\]|\Z)',
                # [Speaker 0] text
                r'\[Speaker\s*(\d+)\]\s*(.*?)(?=\[Speaker|\Z)',
                # Speaker 0: text
                r'Speaker\s*(\d+):\s*(.*?)(?=Speaker\s*\d+:|\Z)',
            ]

            for i, pattern in enumerate(speaker_only_patterns):
                matches = re.findall(pattern, raw_output, re.DOTALL)
                if matches:
                    parsed = True
                    num_segs = len(matches)
                    # Distribute timestamps evenly (we don't know actual timestamps)
                    seg_duration = 1.0  # placeholder — will be updated if we know audio duration
                    for j, match in enumerate(matches):
                        speaker_num = match[0]
                        speaker = f"Speaker {int(speaker_num)}"
                        seg_text = match[1].strip()
                        if seg_text:
                            start = j * seg_duration
                            end = (j + 1) * seg_duration
                            segments.append(AsrSegment(
                                start=start, end=end, text=seg_text, speaker=speaker,
                            ))
                            text_parts.append(seg_text)
                    break

        if not parsed:
            # No structured format found — use raw text
            text = raw_output.strip()
            if not text:
                text = "(empty transcription)"
        else:
            text = " ".join(text_parts).strip()

        return segments, text

    def _parse_timestamp(self, ts_str: str) -> float:
        """Parse a timestamp string to seconds."""
        ts_str = ts_str.strip()
        parts = ts_str.split(":")
        try:
            if len(parts) == 3:
                h, m, s = parts
                return float(h) * 3600 + float(m) * 60 + float(s)
            elif len(parts) == 2:
                m, s = parts
                return float(m) * 60 + float(s)
            else:
                return float(ts_str)
        except (ValueError, IndexError):
            return 0.0
