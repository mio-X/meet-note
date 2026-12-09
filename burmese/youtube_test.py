"""Read Burmese meeting audio (YouTube recordings, any format ffmpeg reads) with the Burmese model as Meet Note does, and with whisper for comparison.

Usage: python youtube_test.py MODEL_DIR AUDIO...
Each file is cut into chunks of at most 15 s at its quietest moments (like the app's chunker), read by the ONNX model,
and written out the way the app writes Burmese lines (no spaces inside a phrase). With --whisper, faster-whisper
large-v3-turbo reads the same chunks in Burmese, so both can be compared side by side.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

RATE, MAX_S, FRAME_S, PHRASE_GAP, LINE_GAP = 16000, 15, 0.04, 0.3, 1.0


def load(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def chunks(wav):
    """at most 15 s, cut at the quietest 100 ms of each chunk's last 2 s"""
    at, win = 0, RATE // 10
    while len(wav) - at > MAX_S * RATE:
        end = at + MAX_S * RATE
        best, cut = None, end
        for w in range(end - 2 * RATE, end - win + 1, win):
            e = float(np.sum(wav[w:w + win] ** 2))
            if best is None or e < best:
                best, cut = e, w + win // 2
        yield at, wav[at:cut]
        at = cut
    yield at, wav[at:]


def burmese_lines(ids, tokens, offset):
    out, prev, toks = [], -1, []
    for f, i in enumerate(ids):
        if i == prev:
            if toks and toks[-1][3] == f - 1 and i > 1:
                toks[-1][2] = (f + 1) * FRAME_S
                toks[-1][3] = f
            continue
        prev = i
        if i > 1 and tokens[i]:
            toks.append([tokens[i], f * FRAME_S, (f + 1) * FRAME_S, f])
    lines, last = [], None
    for text, s, e, _ in toks:
        gap = s - last if last is not None else None
        if gap is None or gap >= LINE_GAP:
            lines.append([offset + s, text])
        elif gap >= PHRASE_GAP:
            lines[-1][1] += " " + text
        else:
            lines[-1][1] += text
        last = e
    return lines


def stamp(sec):
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def main():
    model_dir = Path(sys.argv[1])
    use_whisper = "--whisper" in sys.argv
    files = [a for a in sys.argv[2:] if a != "--whisper"]
    tokens = json.loads((model_dir / "tokens.json").read_text(encoding="utf-8"))
    sess = ort.InferenceSession(str(model_dir / "myanmar_asr.onnx"), providers=["CPUExecutionProvider"])
    whisper = None
    if use_whisper:
        from faster_whisper import WhisperModel
        whisper = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
    for path in files:
        wav = load(path)
        print(f"\n## {Path(path).name} ({len(wav) / RATE / 60:.1f} min)\n")
        took_b = took_w = 0.0
        rows = []
        for at, piece in chunks(wav):
            t = time.perf_counter()
            _, ids = sess.run(None, {"audio": piece[None, :]})
            took_b += time.perf_counter() - t
            mine = burmese_lines(ids[0].tolist(), tokens, at / RATE)
            theirs = ""
            if whisper:
                t = time.perf_counter()
                segs, _ = whisper.transcribe(piece, language="my", beam_size=5, vad_filter=True)
                theirs = "".join(s.text for s in segs).strip()
                took_w += time.perf_counter() - t
            rows.append((at / RATE, " / ".join(l[1] for l in mine), theirs))
        for at, mine, theirs in rows:
            print(f"**{stamp(at)}** Burmese model: {mine or '(nothing)'}  ")
            if whisper:
                print(f"&nbsp;&nbsp;&nbsp;&nbsp;whisper: {theirs or '(nothing)'}  ")
        secs = len(wav) / RATE
        print(f"\nBurmese model: {secs:.0f} s of audio in {took_b:.1f} s (realtime factor {took_b / secs:.3f})" +
              (f"; whisper large-v3-turbo int8: {took_w:.1f} s (realtime factor {took_w / secs:.2f})" if whisper else ""))


if __name__ == "__main__":
    main()
