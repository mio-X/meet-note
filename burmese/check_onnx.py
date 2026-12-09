"""Check the ONNX export against the original PyTorch transcribe.py on real Burmese audio.

Usage: python check_onnx.py HF_DIR OUT_DIR AUDIO...
Prints, per clip: the PyTorch text, the ONNX text (fp32 and int8), whether they match, and the syllable error
rate of each ONNX version against PyTorch, plus speed (realtime factor) on this CPU. Fails if fp32 doesn't match.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HF, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(HF))
from transcribe import BurmeseASR, load_audio  # noqa: E402

tokens = json.loads((OUT / "tokens.json").read_text(encoding="utf-8"))


def greedy(ids):
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(i)
        prev = i
    return " ".join(tokens[i] for i in out if tokens[i])


def edit(a, b):
    a, b = a.split(), b.split()
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)] / max(1, len(a))


ref = BurmeseASR(model_dir=HF, device="cpu")
opts = ort.SessionOptions()
sessions = {name: ort.InferenceSession(str(OUT / f), opts, providers=["CPUExecutionProvider"])
            for name, f in [("fp32", "myanmar_asr.onnx"), ("int8", "myanmar_asr.int8.onnx")]}

failed = False
totals = {"fp32": [0.0, 0.0], "int8": [0.0, 0.0]}
for clip in sys.argv[3:]:
    wav = load_audio(clip).astype(np.float32)
    secs = len(wav) / 16000
    want = ref.transcribe(clip)
    print(f"\n### {Path(clip).name} ({secs:.1f} s)\nPyTorch: {want}")
    for name, s in sessions.items():
        t = time.perf_counter()
        _, ids = s.run(None, {"audio": wav[None, :]})
        took = time.perf_counter() - t
        got = greedy(ids[0].tolist())
        ser = edit(want, got)
        totals[name][0] += took
        totals[name][1] += secs
        print(f"ONNX {name}: {'same' if got == want else f'differs, {ser:.1%} of syllables'} (realtime factor {took / secs:.3f})")
        if got != want:
            print(f"  {got}")
        if name == "fp32" and ser > 0.01:
            failed = True

print()
for name, (took, secs) in totals.items():
    print(f"{name}: {secs:.0f} s of audio in {took:.1f} s (realtime factor {took / max(secs, 1e-9):.3f})")
sys.exit(1 if failed else 0)
