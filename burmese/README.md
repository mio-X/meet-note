# Burmese speech model

Meet Note transcribes Burmese with [freococo/myanmar_asr](https://huggingface.co/freococo/myanmar_asr) (Apache 2.0): a 24M-parameter Conformer trained from scratch on Burmese, with CTC output over 2,566 syllable tokens.

- `export_onnx.py` exports it to ONNX. The graph takes 16 kHz mono samples and computes its own log-mel features (a conv1d DFT, matching torchaudio to 3e-6), so the app only sends audio. Outputs: `logits` and `ids` (argmax per 40 ms frame; greedy CTC: collapse repeats, drop blank 0).
- `check_onnx.py` compares the export with the model's own `transcribe.py`.
- `.github/workflows/burmese-model.yml` runs both on the model's example and 8 FLEURS Burmese clips, then puts `myanmar_asr.onnx` and `tokens.json` on the `burmese-model-v1` release, where the app's build picks them up.

## Results (2026-12-09, GitHub's ubuntu-latest CPU)

| | Matches PyTorch | Speed (realtime factor) | Size |
|---|---|---|---|
| ONNX fp32 | 10 of 10 clips, word for word | 0.02 (274 s of audio in 6.3 s) | 78 MB |
| ONNX int8 (dynamic) | 0 of 10 (16% to 100% of syllables wrong) | 0.02 | 20 MB |

Only fp32 ships. The model reads clips of 15 to 20 s well; on one 135 s clip it drops whole stretches (PyTorch too), so the app reads at most 20 s at a time.
