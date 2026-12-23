"""Canary 1B v2 speech recognition (NVIDIA, CC-BY-4.0).

25 European languages. Of the models measured on Hungarian parliamentary
speech it made the fewest word errors (docs/AUDIT_2026-12.md).
"""
from __future__ import annotations

import gc
import logging
import re
from typing import Optional

import numpy as np

from ....pipeline.engines import AsrEngine, EngineLoadError, EngineRuntimeError
from ...pipeline_types_bridge import (
    AsrOptions, CancelToken, EngineCapabilities, EngineInfo, TranscriptSegment,
)
from ...segments import segments_from_words
from .chunks import SAMPLE_RATE, make_chunks, quietest_cut

logger = logging.getLogger(__name__)

MODEL_ID = "nvidia/canary-1b-v2"
LANGUAGES = ("bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it",
             "lv", "lt", "mt", "pl", "pt", "ro", "ru", "sk", "sl", "es", "sv", "uk")
CAPABILITIES = EngineCapabilities(
    supports_word_timestamps=True, supports_confidence=True,
    supports_language_detection=True, supports_translate=True,
    supports_longform=True, supports_hallucination_mitigation=True,
)

BATCH = 8
FRAME_S = 0.08                # one encoder frame
TOKENS_PER_S = 12             # far more than anyone can say
MIN_SPLIT_S = 6               # a looping piece this long is cut in two
LANGUAGE_SAMPLES = 16         # chunks that vote on the language

# The same few letters over and over ("hahaha...").
_LETTERS = re.compile(r"(\S{1,8}?)\1{7,}", re.IGNORECASE)


def _repeats_allowed(words: int) -> int:
    """People do say "nem, nem, nem", but not a whole sentence three times."""
    return 7 if words == 1 else 4 if words == 2 else 3 if words < 5 else 2


def looks_looped(text: str) -> bool:
    """Did the model get stuck repeating itself?"""
    words = re.findall(r"\w+", text.lower())
    for size in range(1, min(25, len(words) // 3) + 1):
        same = 0
        for a, b in zip(words, words[size:]):
            same = same + 1 if a == b else 0
            if same >= size * _repeats_allowed(size):
                return True
    return _LETTERS.search(text) is not None


class CanaryAsrEngine(AsrEngine):
    __engine_id__ = "canary"

    def __init__(self) -> None:
        self._model = None
        self._processor = None

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="Canary 1B v2", version="2", device="cuda",
                          supports_hungarian=True, capabilities=CAPABILITIES)

    @property
    def capabilities(self) -> EngineCapabilities:
        return CAPABILITIES

    # ── Loading ─────────────────────────────────────────────────────
    def initialize(self) -> None:
        try:
            from transformers import CanaryForConditionalGeneration  # noqa: F401
        except ImportError as e:
            raise EngineLoadError(f"Canary needs transformers 5.27 or newer: {e}") from e

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoProcessor, CanaryForConditionalGeneration

            from ....utils.gpu import get_device
            path = str(self._model_folder())
            device = get_device()
            self._processor = AutoProcessor.from_pretrained(path)
            # Only "eager" attention can be read back, see timing.py.
            self._model = CanaryForConditionalGeneration.from_pretrained(
                path, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
        except Exception as e:
            self.unload()
            raise EngineLoadError(f"Could not load Canary: {e}") from e

    @staticmethod
    def _model_folder():
        from ....downloaders import huggingface_downloader as hub
        folder = hub.get_model_path(MODEL_ID)
        if not (folder / "model.safetensors").is_file():
            hub._download_sync(MODEL_ID)
        return folder

    def unload(self) -> None:
        self._model = self._processor = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def is_ready(self) -> bool:
        return self._model is not None

    # ── Transcription ───────────────────────────────────────────────
    def transcribe(self, audio: np.ndarray, sample_rate: int, options: AsrOptions,
                   cancel: Optional[CancelToken] = None) -> list[TranscriptSegment]:
        if not self.is_ready():
            raise EngineRuntimeError("Canary is not loaded. Call load() first.")
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if sample_rate != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)

        chunks = [c for c in make_chunks(audio, options.speech_regions)
                  if c[1] - c[0] >= SAMPLE_RATE // 10]
        if not chunks:
            return []
        try:
            return self._transcribe_chunks(audio, chunks, options, cancel)
        except RuntimeError as e:
            if "cancelled" in str(e).lower():
                raise
            raise EngineRuntimeError(f"Canary transcription failed: {e}") from e

    def _transcribe_chunks(self, audio, chunks, options, cancel) -> list[TranscriptSegment]:
        def check() -> None:
            if cancel and cancel.is_cancelled:
                raise RuntimeError("Cancelled")

        check()
        language = (options.language or "auto").lower()
        if language == "auto":
            language = self._detect_language(audio, chunks)
        elif language not in LANGUAGES:
            raise EngineRuntimeError(f"Canary does not know this language: {language}")
        target = "en" if options.task == "translate" else language

        # Similar lengths together: less padding, faster.
        order = sorted(range(len(chunks)), key=lambda i: chunks[i][1] - chunks[i][0])
        words: dict[int, list[dict]] = {}
        done, size = 0, BATCH
        while done < len(order):
            check()
            batch = order[done:done + size]
            try:
                results = self._run_batch([audio[slice(*chunks[i])] for i in batch], language, target)
            except Exception as e:
                if type(e).__name__ != "OutOfMemoryError" or size == 1:
                    raise
                size = max(1, size // 2)
                logger.warning("Canary: out of GPU memory, continuing %d at a time", size)
                self._free_memory()
                continue
            words.update(zip(batch, results))
            done += len(batch)
            if options.on_progress:
                options.on_progress(100.0 * done / len(order))

        segments: list[TranscriptSegment] = []
        for i, (start, _end) in enumerate(chunks):
            offset = start / SAMPLE_RATE
            timed = [{**w, "start": w["start"] + offset, "end": w["end"] + offset} for w in words[i]]
            segments += segments_from_words(timed, target)
        return segments

    def _run_batch(self, pieces, language, target) -> list[list[dict]]:
        """Words of each piece, with times from the start of the piece."""
        inputs, tokens = self._generate(pieces, language, target)
        results = self._timed_words(pieces, inputs, tokens)
        for i, ids in enumerate(tokens):
            if looks_looped(self._text(ids)):
                results[i] = self._run_looped(pieces[i], language, target)
        return results

    def _run_looped(self, piece, language, target) -> list[dict]:
        """The model repeated itself: two shorter pieces nearly always help."""
        logger.warning("Canary: repeated text, running a %.1f s piece again", len(piece) / SAMPLE_RATE)
        if len(piece) < MIN_SPLIT_S * SAMPLE_RATE:
            # Too short to cut. Forbidding repeats can distort a word, so it comes last.
            inputs, tokens = self._generate([piece], language, target, no_repeat_ngram_size=4)
            return self._timed_words([piece], inputs, tokens)[0]
        cut = quietest_cut(piece, 0, len(piece) * 2 // 3)
        first, second = self._run_batch([piece[:cut], piece[cut:]], language, target)
        offset = cut / SAMPLE_RATE
        return first + [{**w, "start": w["start"] + offset, "end": w["end"] + offset} for w in second]

    # ── The model itself ────────────────────────────────────────────
    def _inputs(self, pieces, language, target):
        inputs = self._processor.apply_transcription_request(
            audio=list(pieces), source_language=[language] * len(pieces),
            target_language=[target] * len(pieces)).to(self._model.device)
        inputs["input_features"] = inputs["input_features"].to(self._model.dtype)
        return inputs

    def _generate(self, pieces, language, target, **extra):
        import torch
        inputs = self._inputs(pieces, language, target)
        longest = max(len(p) for p in pieces) / SAMPLE_RATE
        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=int(longest * TOKENS_PER_S) + 20, **extra)
        return inputs, getattr(out, "sequences", out)

    def _text(self, ids) -> str:
        return self._processor.tokenizer.decode(ids, skip_special_tokens=True)

    def _detect_language(self, audio, chunks) -> str:
        """One language for the whole recording, by vote."""
        import torch
        longest = sorted(chunks, key=lambda c: c[0] - c[1])[:max(LANGUAGE_SAMPLES, len(chunks) // 2)]
        longest.sort()
        picked = longest[::max(1, len(longest) // LANGUAGE_SAMPLES)][:LANGUAGE_SAMPLES]
        ids = self._processor.tokenizer.convert_tokens_to_ids([f"<|{x}|>" for x in LANGUAGES])
        votes = torch.zeros(len(LANGUAGES))
        for i in range(0, len(picked), BATCH):
            inputs = self._inputs([audio[slice(*c)] for c in picked[i:i + BATCH]], "en", "en")
            prompt = inputs["decoder_input_ids"]
            at = int((prompt[0] == ids[LANGUAGES.index("en")]).nonzero()[0])
            with torch.inference_mode():
                logits = self._model(input_features=inputs["input_features"],
                                     attention_mask=inputs["attention_mask"],
                                     decoder_input_ids=prompt[:, :at]).logits[:, -1, ids]
            votes += logits.float().log_softmax(-1).sum(0).cpu()
        language = LANGUAGES[int(votes.argmax())]
        logger.info("Canary: detected language %s", language)
        return language

    def _timed_words(self, pieces, inputs, tokens) -> list[list[dict]]:
        import torch
        from .timing import token_frames
        tokenizer = self._processor.tokenizer
        with torch.inference_mode():
            out = self._model(input_features=inputs["input_features"],
                              attention_mask=inputs["attention_mask"],
                              decoder_input_ids=tokens, output_attentions=True)
            attention = torch.stack([a.float().mean(1) for a in out.cross_attentions]).mean(0).cpu().numpy()
            chosen = out.logits[:, :-1].float().log_softmax(-1).gather(
                2, tokens[:, 1:, None])[..., 0].exp().cpu().numpy()
        skip = set(tokenizer.all_special_ids)
        prompt = inputs["decoder_input_ids"].shape[1]
        results = []
        for piece, row, look, sure in zip(pieces, tokens.tolist(), attention, chosen):
            at = [i for i in range(prompt, len(row)) if row[i] not in skip]
            if not at:
                results.append([])
                continue
            length = len(piece) / SAMPLE_RATE
            frames = max(1, min(look.shape[1], int(np.ceil(length / FRAME_S))))
            # The attention at position i-1 is the one that produced token i.
            first, last = token_frames(look[[i - 1 for i in at], :frames])
            words: list[dict] = []
            pieces_of: list[list[int]] = []
            names = tokenizer.convert_ids_to_tokens([row[i] for i in at])
            for name, i, a, b in zip(names, at, first, last):
                if name.startswith("▁") or not words:
                    words.append({"start": a * FRAME_S, "end": 0.0, "confidence": []})
                    pieces_of.append([])
                words[-1]["end"] = min(length, (b + 1) * FRAME_S)
                words[-1]["confidence"].append(float(sure[i - 1]))
                pieces_of[-1].append(row[i])
            timed = []
            for word, ids in zip(words, pieces_of):
                text = tokenizer.decode(ids).strip()
                if text:
                    timed.append({"text": text, "start": float(word["start"]), "end": float(word["end"]),
                                  "confidence": sum(word["confidence"]) / len(word["confidence"])})
            # Neighbours can share one frame; words must not overlap.
            for word, following in zip(timed, timed[1:]):
                word["end"] = max(word["start"], min(word["end"], following["start"]))
            results.append(timed)
        return results

    def _free_memory(self) -> None:
        gc.collect()
        import torch
        torch.cuda.empty_cache()
