"""Runs the two Canary networks: sound -> tokens, with times and certainty."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .runtime import device_of, frames, models_folder, open_model

logger = logging.getLogger(__name__)

SOUND_FRAMES = 2504            # 25 s of 10 ms, the longest piece
LOOK_FRAMES = 313              # the same in the encoder's 80 ms steps
CACHE = 336                    # tokens the decoder can remember
END, PAD = 3, 2
SPECIAL = {0, 2, 3, 4}
BATCH = 8


@dataclass
class Written:
    """What the model wrote for one piece of sound."""
    tokens: list[int] = field(default_factory=list)
    looks: list[np.ndarray] = field(default_factory=list)    # where it listened, per token
    sure: list[float] = field(default_factory=list)


class CanaryModel:
    def __init__(self) -> None:
        from tokenizers import Tokenizer
        folder = models_folder() / "canary"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._mel = np.load(folder / "mel.npy")
        self._window = np.pad(np.hanning(400), 56).astype(np.float32)
        self._open(BATCH)

    def _open(self, batch: int) -> None:
        self.batch = batch
        self._encoder = self._decoder = None
        # With fixed sizes DirectML joins this network wrongly (ONNX Runtime 1.24:
        # the numbers differ completely). It is fast without them too.
        self._encoder = open_model("canary/encoder.onnx")
        self._decoder = open_model("canary/decoder.onnx", b=batch, n=1, t=LOOK_FRAMES)
        self.device = device_of(self._encoder)
        import onnxruntime as rt
        self._empty = rt.OrtValue.ortvalue_from_numpy(
            np.zeros((16, batch, 8, CACHE, 128), np.float16), device_of(self._decoder), 0)

    def shrink(self) -> bool:
        """After running out of graphics memory: take fewer pieces at once."""
        if self.batch == 1:
            return False
        logger.warning("Canary: continuing with %d pieces at a time", self.batch // 4 or 1)
        self._open(self.batch // 4 or 1)
        return True

    def prompt(self, language: str, target: str) -> list[int]:
        names = ("<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", f"<|{language}|>",
                 f"<|{target}|>", "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>")
        return [self.tokenizer.token_to_id(name) for name in names]

    # ── Sound ───────────────────────────────────────────────────────
    def features(self, pieces) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((self.batch, SOUND_FRAMES, 128), np.float32)
        used = np.zeros((self.batch, SOUND_FRAMES), np.int64)
        used[:, 0] = 1                                 # unused places: not entirely empty
        for i, piece in enumerate(pieces):
            piece = np.asarray(piece, np.float32)
            count = min(len(piece) // 160, SOUND_FRAMES)
            sharp = np.concatenate([piece[:1], piece[1:] - np.float32(0.97) * piece[:-1]])
            power = np.abs(np.fft.rfft(
                frames(np.pad(sharp, 256), 512, 160)[:count] * self._window, axis=1)).astype(np.float32) ** 2
            mel = np.log(power @ self._mel.T + np.float32(2.0 ** -24))
            x[i, :count] = (mel - mel.mean(0)) / (mel.std(0, ddof=1) + 1e-5)
            used[i, :count] = 1
        return x.astype(np.float16), used

    def listen(self, pieces):
        """The encoder's result; it stays in the memory of the graphics card."""
        x, used = self.features(pieces)
        io = self._encoder.io_binding()
        io.bind_cpu_input("features", x)
        io.bind_cpu_input("features_mask", used)
        for name in ("cross", "mask"):
            io.bind_output(name, self.device)
        self._encoder.run_with_iobinding(io)
        return io.get_outputs()

    # ── Text ────────────────────────────────────────────────────────
    def _step(self, heard, past, tokens, at):
        io = self._decoder.io_binding()
        io.bind_cpu_input("ids", np.asarray(tokens, np.int64).reshape(self.batch, 1))
        io.bind_cpu_input("at", np.array([at], np.int64))
        io.bind_ortvalue_input("cross", heard[0])
        io.bind_ortvalue_input("mask", heard[1])
        io.bind_ortvalue_input("past", past)
        io.bind_output("logp")
        io.bind_output("present", self.device)
        io.bind_output("look")
        self._decoder.run_with_iobinding(io)
        logp, past, look = io.get_outputs()
        return logp.numpy(), past, look.numpy()[:, -1]

    def _read_prompt(self, heard, prompt):
        past = self._empty
        for at, token in enumerate(prompt):
            logp, past, look = self._step(heard, past, [token] * self.batch, at)
        return logp, past, look

    def next_scores(self, pieces, prompt) -> np.ndarray:
        """How likely each token is after `prompt`, per piece."""
        return self._read_prompt(self.listen(pieces), prompt)[0][:len(pieces)]

    def write(self, pieces, prompt, limit: int, never_repeat: int = 0) -> list[Written]:
        heard = self.listen(pieces)
        logp, past, look = self._read_prompt(heard, prompt)
        results = [Written() for _ in pieces]
        running = set(range(len(pieces)))
        limit = min(limit, CACHE - len(prompt))
        for at in range(len(prompt), len(prompt) + limit):
            tokens = [PAD] * self.batch
            for i in sorted(running):
                scores, result = logp[i], results[i]
                if never_repeat:
                    scores = scores.copy()
                    scores[_would_repeat(result.tokens, never_repeat)] = -np.inf
                token = tokens[i] = int(scores.argmax())
                if token == END:
                    running.discard(i)
                    continue
                result.tokens.append(token)
                result.looks.append(look[i].copy())
                result.sure.append(float(np.exp(logp[i, token])))
            if not running or at == len(prompt) + limit - 1:
                break
            logp, past, look = self._step(heard, past, tokens, at)
        return results


def _would_repeat(tokens: list[int], size: int) -> list[int]:
    """Tokens that would complete a group of `size` that is already there."""
    last = tokens[len(tokens) - size + 1:]
    return [tokens[i + size - 1] for i in range(len(tokens) - size + 1) if tokens[i:i + size - 1] == last]
