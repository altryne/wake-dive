<p align="center">
  <img src="assets/icon.png" width="96" height="96" alt="Wake Dive icon">
</p>

<h1 align="center">Wake Dive</h1>

<p align="center">
  Say <strong>"Hey Skydive"</strong> and a tiny menu bar app opens OpenAI Skydive straight into voice mode.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-0D5BFF?style=flat-square" alt="macOS 14+ Apple Silicon">
  <img src="https://img.shields.io/badge/model-60.9%20KB%20INT8-1AB2FF?style=flat-square" alt="60.9 KB INT8 model">
  <img src="https://img.shields.io/badge/engine%20CPU-0.020%25%20of%201%20core-0A8F5B?style=flat-square" alt="0.020% of 1 core">
  <img src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square" alt="Apache-2.0">
</p>

Skydive's voice mode is great until it disconnects itself and never comes back on. I wanted to just say its name and have it ready again, without running yet another heavy always-on listener. So Wake Dive is small on purpose: one native app, a 60.9 KB model, everything on-device, no cloud calls.

## How light is it?

| | Result |
|---|---|
| App bundle | **~3.1 MB** native Swift + C++. No third-party runtime dylibs, no Python, no Electron, no TFLite runtime. |
| Wake-word model | **60.9 KB** INT8, `26,049` params. Fits in L1 cache. |
| Engine alone (300 s of audio, 10,000 inferences) | **0.016% of 1 core** on M4 (`0.049 s`, 6,122× real-time). On M3 Max: **0.020%** on a P-core (`0.060 s`, 5,017× real-time), **0.088%** on an E-core (`0.264 s`). |
| Live mic (M3 Max, `4096`-frame buffer, 10 s, ungated) | **0.25% of 1 core** (`0.15%` user + `0.10%` kernel), `11.7 Hz` wakeups, `19.7 MB` RSS (`wakedive-cli`) |
| For reference: macOS default `512`-frame buffer | `0.92%` of 1 core, `93.7 Hz` wakeups (earlier `wakedive-cli` check) |

## How it stays out of your way

- **No interpreter.** A small ARM64 NEON engine (`vdotq_s32`) reads the `.tflite` FlatBuffer directly into mirrored ring buffers and streams it. Apple Accelerate (`vDSP`) handles resampling and FFTs.
- **Few wakeups.** Audio arrives in `~85 ms` bursts (`4096` frames at 48 kHz, scaled to `1024` frames on 16 kHz USB mics so webcams don't add lag). The audio callback is lock-free, and processing runs single-threaded on an efficiency core.
- **Optional silence skip** with a `0.85 s` pre-roll buffer. It's off by default, since continuous listening already costs `0.15%` user CPU.
- **Optional Voice Match.** Click **Set up…** to record five `"Hey Skydive"` samples so only your voice wakes Skydive. It downloads the Apache-2.0 [3D-Speaker](https://github.com/modelscope/3D-Speaker) CAM++ Core ML model (`6.6 MB`, INT8, SHA-256 verified) once from the [`models-v1`](https://github.com/altryne/wake-dive/releases/tag/models-v1) release, runs locally on CPU in `~3-6 ms` alongside the speech check (`0%` idle CPU, lazy-loaded), and stores your voiceprint locally in `~/Library/Application Support/WakeDive/voiceprint.json` (`0600`).
- **Optional double-check.** On-device `SFSpeechRecognizer` only runs *after* the model fires, so it costs `0%` while idle. Turning it on lowers the wake threshold from `0.96` to `0.90` for easier detection (and falls back to `0.96` if macOS Dictation is disabled).
- **Mic closes completely** (0% audio CPU) while Skydive is talking, while another app uses your mic, during sleep, or when your display is off, locked, or switched away. Dictation apps like Hex that keep a mic warm get a one-click **Ignore**; passive visualizers like Codex's `system-audio-spectrum` are ignored automatically.
- **Multi-Mac aware.** Got a laptop and a Mac mini? A Mac with keyboard or mouse input in the last 30 minutes (configurable) triggers right away. A dormant Mac does a `250 ms` UDP check on the local network first (no idle traffic), so only the Mac you're using opens Skydive.
- **AirPods stay in stereo.** It defaults to the built-in mic, or the default non-Bluetooth external mic on a Mac mini.
- **No idle UI.** No Dock icon, no background timers. The level meter only updates while the popover is open.

## Install

Requires **macOS 14.0+ on Apple Silicon**. A signed `.dmg` will be on [Releases](https://github.com/altryne/wake-dive/releases) once published. To build from source you need Xcode Command Line Tools (`swift`); `build_app.sh` handles the `MacOSX.sdk` fallback on CLT-only macOS 27 for you.

```bash
git clone https://github.com/altryne/wake-dive.git && cd wake-dive
./scripts/build_app.sh --install
open /Applications/WakeDive.app
```

To keep Accessibility approved across rebuilds, sign with your own identity: `CODESIGN_ID="…" CODESIGN_KEYCHAIN=~/Library/Keychains/login.keychain-db ./scripts/build_app.sh --install`. Only set `BUNDLE_TFLITE=1` if you want to bundle `libtensorflowlite_c.dylib` for a custom non-MixedNet `.tflite` model. `scripts/release.sh` builds a signed, notarized `.dmg` locally, and `--publish` uploads it to GitHub Releases.

On first launch, macOS will ask for a few permissions:

- **Microphone**, to hear the wake phrase.
- **Accessibility**, to open Skydive with `⌃Space` and switch it to voice mode. Click **Enable** and a small floating window appears so you can drag the Wake Dive icon straight into System Settings. If Skydive is already open in typing mode (or showing its disconnected `"Control computer"` pill), Wake Dive presses its voice button via Accessibility, falls back to a `⌘D` sent only to Skydive's process so shortcuts never leak into your browser, and confirms the active voice UI via both CoreAudio and Accessibility.
- **Speech Recognition** (optional), for the on-device double-check.
- **Local Network**, only if you run it on more than one Mac.

*(macOS shows its standard orange menu bar indicator while Wake Dive is actively listening.)*

## How the model was trained

The model is [microWakeWord](https://github.com/kahrendt/microWakeWord) v2 (`MixedNet`, quantized to INT8). It learned from **26,000** synthetic `"Hey Skydive"` clips made with Piper across 1,000+ US, UK, and multi-accent voices, **16,000** hard negatives across 187 confusable phrases, and **26,000** everyday conversational negatives across 12,000 phrases, with accented voices balanced on both sides. Clips got room reverb, music, and background noise mixed in, then trained for 40,000 steps against ambient speech, noise, and MUSAN.

How it holds up:

- **0 false positives across 6 phase-hours** of held-out conversational speech at `0.96` (model alone, no double-check).
- **95.12% recall at 0.00 false accepts/hr** at `0.98` on the noisy DiPCo test set (`96.46%` at `0.375` FA/hr at `0.93`).
- **37/40 recall with 0/30 false positives** on unseen macOS voices. The 3 misses are legacy robotic formant voices.

Full numbers are in [Models/MODEL_CARD.md](Models/MODEL_CARD.md), and the scripts to train your own are in [`training/`](training/).

## Credits

Thanks to **[CoreWeave](https://www.coreweave.com/)** for the GPUs. The whole training run took about 58 minutes on an RTX PRO 6000 Blackwell sandbox.

Built as part of **[The Forge](https://thursdai.news/forge)**.

## License

The app and training scripts are [Apache-2.0](LICENSE), including Apache-2.0 / BSD-3-Clause TFLite Micro frontend components. The optional Voice Match model is converted from [3D-Speaker](https://github.com/modelscope/3D-Speaker) (`CAM++`, VoxCeleb, Apache-2.0). The pretrained `Models/hey_skydive.tflite` weights are for non-commercial personal use only; see [Models/MODEL_CARD.md](Models/MODEL_CARD.md).

*Wake Dive is an independent project and is not affiliated with or endorsed by OpenAI.*
