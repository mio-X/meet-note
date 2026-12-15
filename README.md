# Meet Note

Private AI meeting notes for **Windows**, with **Burmese (မြန်မာ) speech recognition**.

Meet Note is a Windows-only version of [Yogurt](https://github.com/FrigadeHQ/yogurt) by Frigade (MIT licensed). Like Yogurt, it records your microphone and call audio and transcribes and summarizes on your own computer, with no bot in the call.

## What's different from Yogurt

- **Windows only.** The Mac and Linux helpers and build targets, the iOS app, the share server and the third-party integrations were removed.
- **Burmese transcription (in progress).** Burmese speech will be transcribed by [freococo/myanmar_asr](https://huggingface.co/freococo/myanmar_asr) (Apache 2.0). whisper.cpp stays as the backup for other languages.
- **Its own profile.** Meet Note keeps its data in `%APPDATA%\Meet Note`, separate from an installed Yogurt.

## Models

Burmese is transcribed by freococo/myanmar_asr (Apache 2.0) through ONNX Runtime. Other languages use Parakeet TDT 0.6B v3 (NVIDIA, CC BY 4.0) for the 25 languages it covers and Whisper for the rest, both through whisper.cpp; Whisper also reads Burmese when the Burmese model fails. After a meeting, the other side's speakers are told apart by voice with TitaNet Large (NVIDIA, CC BY 4.0) through sherpa-onnx and ONNX Runtime. Summaries and answers use a local open-weight model run through llama.cpp.

## Using Burmese

First download **Myanmar ASR** in Settings → Models → Burmese speech models (78 MB; the installer doesn't include it). Without it, Whisper reads Burmese.

Pick **Burmese** as the spoken language (the note's footer, or Settings → Language). Every chunk is then read by the Burmese model. In Multi-language, a track Whisper hears as Burmese moves to the Burmese model once it is sure.

To read a saved recording again with another model, use **Re-transcribe…** beside Clean/Verbatim (or the note's **⋯** menu → **Transcribe again with…**) and pick Myanmar ASR, Myanmar ASR OpenSLR-80 (the same model tuned on Google's OpenSLR-80 read speech), Nara SAR, Raj 1.7B, Whisper, or Automatic.

**Nara SAR** ([YeeNyunn/nara-sar](https://huggingface.co/YeeNyunn/nara-sar), Apache 2.0, from Meta's omniASR-CTC-300M) is an optional 450 MB download in Settings → Models, copied unchanged to this repo's `nara-sar-v1` release. Its decoder (beam search with its character language model and Burmese syllable rules) is ported to TypeScript in `app/src/main/asr/naraDecoder.ts` and gives the same text as its Python on Mio's meetings. It reads about 6 times faster than real time on 4 cores.

**Raj 1.7B** ([aungzaythant/Raj-1.7B](https://huggingface.co/aungzaythant/Raj-1.7B), Apache 2.0, built on Qwen3-ASR) is an optional 2.2 GB download in Settings → Models, run by llama.cpp's llama-server (MIT, built by `.github/workflows/burmese-raj-runtime.yml`). It adds punctuation, writes numbers as digits and keeps English words in English, but takes a few times the recording's length without a graphics card, so it is for Re-transcribe only, not live meetings.

**Clean** view in Burmese leaves out lines that are only a yes (ဟုတ်, ဟုတ်ကဲ့, အင်း, အေး…) unless they answer a question, drops filler phrases (အင်း, အဲ, အော်) and phrases said twice in a row, and ends a statement with ။. Verbatim still shows every word.

## Build

You need Node.js 24, pnpm 10.7.0, CMake, Rust, the Vulkan SDK and the Visual Studio C++ Build Tools.

```sh
pnpm install --frozen-lockfile
pnpm -C app native   # builds the audio, system and transcription helpers
pnpm dev             # opens Meet Note from source
pnpm -C app build
pnpm -C app exec electron-builder --win
```

The installer lands in `app/dist/`. GitHub Actions (`.github/workflows/windows.yml`) also builds it on every push to `main` and uploads it as the run's artifact.

More detail: [docs/building.md](docs/building.md).

## License

MIT, as Yogurt. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
