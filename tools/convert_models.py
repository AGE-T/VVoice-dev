"""Makes the folder vibevoice-models from the original PyTorch models.

    python tools/convert_models.py <Canary folder> [output folder]

Needed only when a model changes. Runs in an environment of its own, with
torch (CUDA), torchaudio, transformers>=5.27, pyannote.audio and onnx. The first
argument is a copy of huggingface.co/nvidia/canary-1b-v2; the pyannote models come
from the Hugging Face cache or, with a token in HF_TOKEN, from their site.
"""
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

LAYERS, HEADS, HEAD = 8, 8, 128
CACHE = 336                    # tokens of a piece at most, the prompt included


def export(network, inputs, path: Path, names, results, sizes) -> None:
    torch.onnx.export(network, inputs, str(path), input_names=names, output_names=results,
                      dynamic_axes=sizes, opset_version=17, dynamo=False, do_constant_folding=True)


# ── Canary ──────────────────────────────────────────────────────────
def split(x):
    return x.view(x.shape[0], -1, HEADS, HEAD).transpose(1, 2)


def attend(q, k, v, mask):
    looks = torch.matmul(q, k.transpose(2, 3)) * HEAD ** -0.5 + mask
    looks = torch.softmax(looks.float(), -1).to(q.dtype)
    x = torch.matmul(looks, v).transpose(1, 2)
    return x.reshape(x.shape[0], -1, HEADS * HEAD), looks


class Encoder(nn.Module):
    """Also computes the keys and values the decoder needs in every step."""
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        layers = model.model.decoder.layers
        self.k = nn.ModuleList(layer.encoder_attn.k_proj for layer in layers)
        self.v = nn.ModuleList(layer.encoder_attn.v_proj for layer in layers)

    def forward(self, features, mask):
        out = self.encoder(features, attention_mask=mask.bool())
        h = out.last_hidden_state
        cross = torch.stack([split(p(h)) for pair in zip(self.k, self.v) for p in pair])
        return cross, out.attention_mask.to(torch.int64)


class Decoder(nn.Module):
    """A memory of fixed size: `at` are the places of the new tokens in it."""
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.out = model.proj_out
        self.register_buffer("positions",
                             self.decoder.pos_emb.positional_embedding.half() / math.sqrt(HEADS * HEAD))

    def forward(self, ids, at, past, cross, mask):
        d = self.decoder
        h = d.embedding_layernorm(d.embed_tokens(ids) + self.positions[at])
        later = (torch.arange(past.shape[3], device=ids.device)[None] > at[:, None]).to(torch.float16) * -60000.0
        padding = ((1 - mask.to(torch.float16)) * -60000.0)[:, None, None, :]
        places = at[None, None, :, None].expand(ids.shape[0], HEADS, ids.shape[1], HEAD)
        present, looks = [], 0
        for i, layer in enumerate(d.layers):
            x, a = layer.input_layernorm(h), layer.self_attn
            k = past[2 * i].scatter(2, places, split(a.k_proj(x)))
            v = past[2 * i + 1].scatter(2, places, split(a.v_proj(x)))
            present += [k, v]
            h = h + a.o_proj(attend(split(a.q_proj(x)), k, v, later)[0])
            x, a = layer.post_attention_layernorm(h), layer.encoder_attn
            result, look = attend(split(a.q_proj(x)), cross[2 * i], cross[2 * i + 1], padding)
            looks = looks + look.float().mean(1)
            h = h + a.o_proj(result)
            h = h + layer.mlp(layer.final_layernorm(h))
        scores = torch.log_softmax(self.out(d.norm(h)[:, -1]).float(), -1)
        return scores, torch.stack(present), looks / LAYERS


def canary(source: Path, target: Path) -> None:
    from transformers import AutoProcessor, CanaryForConditionalGeneration
    target.mkdir(parents=True)
    model = CanaryForConditionalGeneration.from_pretrained(
        source, dtype=torch.float16, attn_implementation="eager").cuda().eval()
    features = torch.randn(2, 1200, 128, dtype=torch.float16).cuda()
    mask = torch.ones(2, 1200, dtype=torch.int64).cuda()
    mask[1, 900:] = 0
    encoder = Encoder(model)
    cross, short_mask = encoder(features, mask)
    past = torch.zeros(2 * LAYERS, 2, HEADS, CACHE, HEAD, dtype=torch.float16).cuda()
    ids = torch.randint(5, 100, (2, 2)).cuda()
    parts = {
        "encoder": (encoder, (features, mask), ["features", "features_mask"], ["cross", "mask"],
                    {"features": {0: "b", 1: "f"}, "features_mask": {0: "b", 1: "f"},
                     "cross": {1: "b", 3: "t"}, "mask": {0: "b", 1: "t"}}),
        "decoder": (Decoder(model), (ids, torch.arange(2).cuda(), past, cross, short_mask),
                    ["ids", "at", "past", "cross", "mask"], ["logp", "present", "look"],
                    {"ids": {0: "b", 1: "n"}, "at": {0: "n"}, "past": {1: "b"}, "cross": {1: "b", 3: "t"},
                     "mask": {0: "b", 1: "t"}, "logp": {0: "b"}, "present": {1: "b"},
                     "look": {0: "b", 1: "n", 2: "t"}})}
    for name, (network, inputs, names, results, sizes) in parts.items():
        raw = target / "raw"
        raw.mkdir()
        export(network, inputs, raw / f"{name}.onnx", names, results, sizes)
        onnx.save(onnx.load(raw / f"{name}.onnx"), target / f"{name}.onnx", save_as_external_data=True,
                  all_tensors_to_one_file=True, location=f"{name}.onnx.data", size_threshold=1024)
        shutil.rmtree(raw)
        print(name, "done", flush=True)
    mel = np.asarray(AutoProcessor.from_pretrained(source).feature_extractor.mel_filters, np.float32)
    np.save(target / "mel.npy", mel if mel.shape[0] == 128 else mel.T)
    shutil.copy2(source / "tokenizer.json", target)


# ── Speakers ────────────────────────────────────────────────────────
class Segmentation(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, sound):
        return self.network(sound[:, None])


class Voices(nn.Module):
    """The voice prints of three speakers with one run of the heavy part."""
    def __init__(self, network):
        super().__init__()
        self.r = network

    def forward(self, fbank, w):               # b,998,80 and b,3,125
        h = self.r.forward_frames(fbank)
        h = h.reshape(h.shape[0], 2560, 125).transpose(1, 2)
        v1 = w.sum(2, keepdim=True) + 1e-8
        mean, square = torch.matmul(w, h) / v1, torch.matmul(w, h * h)
        v2 = (w * w).sum(2, keepdim=True)
        variance = ((square - 2 * mean * torch.matmul(w, h) + mean * mean * w.sum(2, keepdim=True))
                    / (v1 - v2 / v1 + 1e-8))
        return self.r.seg_1(torch.cat([mean, torch.sqrt(torch.clamp(variance, min=0.0))], -1))


def speakers(target: Path) -> None:
    import torchaudio.compliance.kaldi as kaldi
    from pyannote.audio import Pipeline
    target.mkdir(parents=True)
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    network = pipeline._segmentation.model.eval().cpu()
    voice = pipeline._embedding.model_.eval().cpu()
    sound = torch.randn(2, 1, 160000)
    export(Segmentation(network), (sound[:, 0],), target / "segmentation.onnx", ["sound"], ["classes"],
           {"sound": {0: "b"}, "classes": {0: "b"}})
    fbank, weights = voice.compute_fbank(sound * 0.05), (torch.rand(2, 3, 125) > 0.5).float()
    mine, theirs = Voices(voice.resnet)(fbank.clone(), weights), voice.resnet(fbank.clone(), weights=weights)[1]
    assert (mine - theirs).abs().max() < 1e-3, "the voice prints differ from pyannote's"
    export(Voices(voice.resnet), (fbank, weights), target / "embedding.onnx", ["fbank", "weights"], ["voice"],
           {k: {0: "b"} for k in ("fbank", "weights", "voice")})
    mel = kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)[0]
    np.save(target / "mel.npy", nn.functional.pad(mel, (0, 1)).numpy())


def silence(target: Path) -> None:
    folder = torch.hub._get_cache_or_reload("snakers4/silero-vad", False, True, "load")
    shutil.copy2(Path(folder, "src/silero_vad/data/silero_vad.onnx"), target)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "vibevoice-models"
    if out.exists():
        raise SystemExit(f"{out} is already there; move it away first.")
    with torch.inference_mode():
        speakers(out / "speakers")
        canary(Path(sys.argv[1]), out / "canary")
    silence(out)
    print("Ready:", out)
