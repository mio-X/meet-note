# Meet Note

Private AI meeting notes for **Windows**, with **Burmese (မြန်မာ) speech recognition**.

Meet Note is a Windows-only version of [Yogurt](https://github.com/FrigadeHQ/yogurt) by Frigade (MIT licensed). Like Yogurt, it records your microphone and call audio and transcribes and summarizes on your own computer, with no bot in the call.

## What's different from Yogurt

- **Windows only.** The Mac and Linux helpers and build targets, the iOS app, the share server and the third-party integrations were removed.
- **Burmese transcription (in progress).** Burmese speech will be transcribed by [freococo/myanmar_asr](https://huggingface.co/freococo/myanmar_asr) (Apache 2.0). whisper.cpp stays as the backup for other languages.
- **Its own profile.** Meet Note keeps its data in `%APPDATA%\Meet Note`, separate from an installed Yogurt.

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
