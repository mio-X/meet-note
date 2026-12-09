"""Export freococo/myanmar_asr (Conformer CTC) to ONNX for Meet Note.

The exported graph takes 16 kHz mono float32 audio, shape (1, samples), and returns
  logits: (1, frames, vocab)  CTC logits, one frame per 40 ms
  ids:    (1, frames)         argmax token per frame (greedy CTC: collapse repeats, drop blank 0)
The log-mel front end (torchaudio MelSpectrogram, log, CMVN) is built from plain ops (conv1d DFT), so the
ONNX file needs no STFT operator and the app only has to send samples in.

Usage: python export_onnx.py HF_DIR OUT_DIR
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

HF = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(HF))
from model import load_model  # noqa: E402

N_FFT, HOP, N_MELS, SR = 400, 160, 80, 16000


class LogMel(nn.Module):
    """torchaudio.transforms.MelSpectrogram(16000, n_fft=400, win_length=400, hop_length=160, n_mels=80)
    (center=True, reflect padding, periodic Hann window, power 2, HTK mel scale, no norm), then log(clamp 1e-5) and CMVN."""

    def __init__(self, mean, std):
        super().__init__()
        n_bins = N_FFT // 2 + 1
        window = torch.hann_window(N_FFT, periodic=True)
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(n_bins, dtype=torch.float64)
        ang = 2 * math.pi * k[:, None] * n[None, :] / N_FFT
        self.register_buffer("cos_k", (torch.cos(ang) * window).float().unsqueeze(1))   # (bins, 1, n_fft)
        self.register_buffer("sin_k", (-torch.sin(ang) * window).float().unsqueeze(1))
        fb = torchaudio.functional.melscale_fbanks(n_bins, 0.0, SR / 2, N_MELS, SR, norm=None, mel_scale="htk")
        self.register_buffer("fb", fb.float())                                             # (bins, mels)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, wav):                                   # (1, N)
        x = F.pad(wav.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")   # (1, 1, N + n_fft)
        re = F.conv1d(x, self.cos_k, stride=HOP)              # (1, bins, frames)
        im = F.conv1d(x, self.sin_k, stride=HOP)
        power = re * re + im * im
        mel = torch.matmul(power.transpose(1, 2), self.fb)    # (1, frames, mels)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return (mel - self.mean) / (self.std + 1e-9)


class Exported(nn.Module):
    def __init__(self, asr, mean, std):
        super().__init__()
        self.feat = LogMel(mean, std)
        self.asr = asr

    def forward(self, wav):
        mel = self.feat(wav)
        x = self.asr.frontend(mel)
        for blk in self.asr.blocks:
            x = blk(x, key_pad_mask=None)
        logits = self.asr.ctc_fc(self.asr.enc_norm(x))
        return logits, torch.argmax(logits, dim=-1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmvn = json.loads((HF / "cmvn.json").read_text(encoding="utf-8"))
    asr = load_model(HF / "model.safetensors", device="cpu")
    model = Exported(asr, cmvn["mean"], cmvn["std"]).eval()

    # the front end must match torchaudio's before the graph is exported
    wav = torch.randn(1, SR * 3) * 0.1
    ref = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP, n_mels=N_MELS)(wav)
    ref = torch.log(ref.clamp(min=1e-5))
    ref = ((ref - model.feat.mean.unsqueeze(-1)) / (model.feat.std.unsqueeze(-1) + 1e-9)).transpose(1, 2)
    got = model.feat(wav)
    diff = (ref - got).abs().max().item()
    print(f"front end vs torchaudio: max abs diff {diff:.2e}")
    assert diff < 1e-3, diff

    path = OUT / "myanmar_asr.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, (wav,), str(path), input_names=["audio"], output_names=["logits", "ids"],
            dynamic_axes={"audio": {1: "samples"}, "logits": {1: "frames"}, "ids": {1: "frames"}},
            opset_version=17, dynamo=False,
        )
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")

    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = OUT / "myanmar_asr.int8.onnx"
    # MatMul only: onnxruntime has no CPU ConvInteger, and the front end stays exact
    quantize_dynamic(str(path), str(q), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    print(f"wrote {q} ({q.stat().st_size / 1e6:.1f} MB)")

    # the vocabulary as a plain list, index = token id
    vocab = json.loads((HF / "vocab.json").read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    (OUT / "tokens.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
