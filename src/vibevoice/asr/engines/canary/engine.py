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

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(name="Canary 1B v2", version="2", device="gpu",
                          supports_hungarian=True, capabilities=CAPABILITIES)

    @property
    def capabilities(self) -> EngineCapabilities:
        return CAPABILITIES

    # ── Loading ─────────────────────────────────────────────────────
    def initialize(self) -> None:
        pass

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from ....native.canary import CanaryModel
            self._model = CanaryModel()
        except Exception as e:
            self.unload()
            raise EngineLoadError(f"Could not load Canary: {e}") from e

    def unload(self) -> None:
        self._model = None
        gc.collect()

    def is_ready(self) -> bool:
        return self._model is not None

    # ── Transcription ───────────────────────────────────────────────
    def transcribe(self, audio: np.ndarray, sample_rate: int, options: AsrOptions,
                   cancel: Optional[CancelToken] = None) -> list[TranscriptSegment]:
        if not self.is_ready():
            raise EngineRuntimeError("Canary is not loaded. Call load() first.")
        audio = np.asarray(audio, dtype=np.float32).flatten()
        if sample_rate != SAMPLE_RATE:
            import soxr
            audio = soxr.resample(audio, sample_rate, SAMPLE_RATE)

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
        done = 0
        while done < len(order):
            check()
            batch = order[done:done + self._model.batch]
            try:
                results = self._run_batch([audio[slice(*chunks[i])] for i in batch], language, target)
            except Exception as e:
                logger.warning("Canary: a step failed: %s", e)
                if not self._model.shrink():
                    raise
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

    def _run_batch(self, pieces, language, target, **extra) -> list[list[dict]]:
        """Words of each piece, with times from the start of the piece."""
        if len(pieces) > self._model.batch:
            return [w for piece in pieces for w in self._run_batch([piece], language, target, **extra)]
        longest = max(len(p) for p in pieces) / SAMPLE_RATE
        written = self._model.write(pieces, self._model.prompt(language, target),
                                    int(longest * TOKENS_PER_S) + 20, **extra)
        return [self._run_looped(piece, language, target)
                if not extra and looks_looped(self._text(w.tokens)) else self._timed_words(piece, w)
                for piece, w in zip(pieces, written)]

    def _run_looped(self, piece, language, target) -> list[dict]:
        """The model repeated itself: two shorter pieces nearly always help."""
        logger.warning("Canary: repeated text, running a %.1f s piece again", len(piece) / SAMPLE_RATE)
        if len(piece) < MIN_SPLIT_S * SAMPLE_RATE:
            # Too short to cut. Forbidding repeats can distort a word, so it comes last.
            return self._run_batch([piece], language, target, never_repeat=4)[0]
        cut = quietest_cut(piece, 0, len(piece) * 2 // 3)
        first, second = self._run_batch([piece[:cut], piece[cut:]], language, target)
        offset = cut / SAMPLE_RATE
        return first + [{**w, "start": w["start"] + offset, "end": w["end"] + offset} for w in second]

    def _text(self, ids) -> str:
        return self._model.tokenizer.decode(ids, skip_special_tokens=True)

    def _detect_language(self, audio, chunks) -> str:
        """One language for the whole recording, by vote."""
        longest = sorted(chunks, key=lambda c: c[0] - c[1])[:max(LANGUAGE_SAMPLES, len(chunks) // 2)]
        longest.sort()
        picked = longest[::max(1, len(longest) // LANGUAGE_SAMPLES)][:LANGUAGE_SAMPLES]
        ids = [self._model.tokenizer.token_to_id(f"<|{x}|>") for x in LANGUAGES]
        before = self._model.prompt("en", "en")[:3]    # the language comes next
        votes = np.zeros(len(LANGUAGES))
        size = self._model.batch
        for i in range(0, len(picked), size):
            scores = self._model.next_scores([audio[slice(*c)] for c in picked[i:i + size]], before)[:, ids]
            votes += (scores - np.logaddexp.reduce(scores, axis=1, keepdims=True)).sum(0)
        language = LANGUAGES[int(votes.argmax())]
        logger.info("Canary: detected language %s", language)
        return language

    def _timed_words(self, piece, written) -> list[dict]:
        from ....native.canary import SPECIAL
        from .timing import token_frames
        at = [i for i, token in enumerate(written.tokens) if token not in SPECIAL]
        if not at:
            return []
        tokenizer = self._model.tokenizer
        length = len(piece) / SAMPLE_RATE
        frames = max(1, int(np.ceil(length / FRAME_S)))
        first, last = token_frames(np.stack([written.looks[i] for i in at])[:, :frames])
        words: list[dict] = []
        for i, a, b in zip(at, first, last):
            token = written.tokens[i]
            if tokenizer.id_to_token(token).startswith("▁") or not words:
                words.append({"ids": [], "start": float(a * FRAME_S), "end": 0.0, "sure": []})
            words[-1]["end"] = float(min(length, (b + 1) * FRAME_S))
            words[-1]["sure"].append(written.sure[i])
            words[-1]["ids"].append(token)
        timed = [{"text": text, "start": w["start"], "end": w["end"],
                  "confidence": sum(w["sure"]) / len(w["sure"])}
                 for w in words if (text := tokenizer.decode(w["ids"]).strip())]
        # Neighbours can share one frame; words must not overlap.
        for word, following in zip(timed, timed[1:]):
            word["end"] = max(word["start"], min(word["end"], following["start"]))
        return timed
