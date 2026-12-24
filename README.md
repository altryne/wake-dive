<p align="center">
  <img src="assets/icon.png" width="96" height="96" alt="Wake Dive icon">
</p>

<h1 align="center">Wake Dive</h1>

<p align="center">
  <strong>Say "Hey Skydive." Keep your hands where they are.</strong><br>
  A tiny, fully local wake word for OpenAI Skydive on macOS and Windows.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-232023?style=flat-square" alt="macOS 14+ on Apple Silicon">
  <img src="https://img.shields.io/badge/Windows-x64-232023?style=flat-square" alt="Windows x64">
  <img src="https://img.shields.io/badge/model-60.9%20KB%20INT8-dc1f3a?style=flat-square" alt="Wake-word model: 60.9 KB INT8">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square" alt="License: Apache-2.0"></a>
</p>

When Skydive disconnects, say **"Hey Skydive"** to get back into voice mode. Wake Dive listens locally from the Mac menu bar or the [Windows system tray](windows/README.md).

## One wake engine, two platforms

We rewrote the wake engine in [Blood](https://github.com/anomalyco/blood). macOS and Windows now share the [model, voice checks and device selection](shared/). Each app keeps its native controls and microphone permissions.

Our first port took 555 ms to process five minutes of audio. Three optimization passes later, it processed **50 minutes in 218 ms** on an M4 Mac mini. The original C++ engine took 336 ms on the same 50-minute test.

[![Three passes took the Blood engine from 111.06 to 4.36 milliseconds per minute of audio. The final version used 35.2% less time than C++ on the M4.](assets/blood-three-passes.gif)](BLOOD.md)

[Read the three-pass story](BLOOD.md) or [inspect the offline benchmark](BENCHMARK.md).

## Try Wake Dive 0.5

- **Windows x64**. Run `windows/build.ps1` and open `windows/build/0.5.0/WakeDive.exe`. Choose **Train my voice** three times. Select **Test locally** to check detection without sharing.
- **Apple Silicon**. Use Blood 0.0.21 and run `bash scripts/build_app.sh`. For Swift tests, run `bash scripts/build_blood.sh` before `swift test`. Use `blood test shared --release` for cross-platform tests from the repository root.
- **Multiple devices**. Enable coordination on the same trusted LAN. WDV1 uses UDP 47891, recent input activity, the loudest 100 ms window and a device ID tie-breaker. No audio or voiceprints are sent between devices. Profiles must be enrolled on each device.

## Voice Match

Set up Voice Match on each device, or explicitly turn it off to allow nearby speakers to wake the app. A voiceprint can yield false accepts and false rejections, including on replayed speech. It cannot authenticate a user. Both platforms use the same wake weights, speaker feature extraction and similarity rules. Windows executes CAM++ through the system ONNX Runtime. Mac uses Core ML.

### Mac menu bar

- It uses [3D-Speaker](https://github.com/modelscope/3D-Speaker)'s `CAM++` Core ML model (INT8 weights, FP32 compute), a one-time `6.55 MB` download from the [`models-v1`](https://github.com/altryne/wake-dive/releases/tag/models-v1) release, verified by SHA-256.
- Matching takes `~3-6 ms` on CPU (`4.1 ms` on M4), alongside the speech check. It loads only when needed and uses `0%` CPU at idle.
- If the voice doesn't match, nothing opens. Your voiceprint stays in `~/Library/Application Support/WakeDive/voiceprint.json`, readable only by your user (`0600`).

**Few false wakes.** The model trained against 16,000 deliberately confusing clips and had `0` false positives across 6 phase-hours of held-out speech at the `0.96` threshold. If you allow Speech Recognition, Apple's on-device `SFSpeechRecognizer` double-checks each hit. That lets the threshold drop to `0.90` for easier detection, and it costs nothing while idle. If macOS Dictation is disabled, the threshold goes back to `0.96`.

**No stray shortcuts.** Skydive might be in typing mode, or parked on its disconnected `"Control computer"` pill. Wake Dive presses Skydive's own voice button through Accessibility. If that fails, it sends `⌘D` to Skydive's process only, so it never bookmarks a browser tab. Then it checks CoreAudio and Accessibility for signs that voice mode is live.

**The most active device answers.** Have a laptop and a Mac mini in the same room? The one with keyboard or mouse input in the last 30 minutes (configurable) triggers right away. A dormant Mac first does a `250 ms` UDP check on your local network. There's no network traffic between wakes.

**Closed when you're away.** The mic shuts off completely (`0%` audio CPU) when your Mac sleeps, or when the display is off, locked, or switched away.

**Local detection.** Wake Dive never uploads your audio. Skydive handles microphone and screen sharing after activation.

### How the Mac app stays out of your way

- **Plays nice with other apps.** The mic closes while Skydive talks or another app is recording. Dictation apps like Hex that keep the mic warm get a one-click **Ignore**, and Codex's `com.openai.codex.system-audio-spectrum` is ignored automatically.
- **Leaves your AirPods in full stereo.** It listens on the built-in mic, or on a Mac mini, your default non-Bluetooth external mic.
- **Wakes the CPU less often.** Audio arrives in `~85 ms` bursts (`4096` frames at 48 kHz, scaled to `1024` at 16 kHz for USB webcams). The callback is lock-free, and one efficiency-core worker does the rest.
- **Can skip silence.** An optional gate keeps a `0.85 s` pre-roll so your first syllable survives. It's off by default because listening is already so cheap.
- **Has almost no UI.** No Dock icon, no idle timers. The level meter only updates while the popover is open.

## Previous published Mac release

The download below predates the Blood port. Build from this branch for the shared engine.

Requires **macOS 14.0+ on Apple Silicon**.

1. Download **[WakeDive-0.1.0-arm64.dmg](https://github.com/altryne/wake-dive/releases/download/v0.1.0/WakeDive-0.1.0-arm64.dmg)** (`~2 MB`, signed and notarized by Apple). Or browse [Releases](https://github.com/altryne/wake-dive/releases/latest) for the `.zip` and SHA-256 checksums.
2. Open the `.dmg`, drag **Wake Dive** into **Applications**, and launch it.

On first launch, macOS may request these permissions.

- **Microphone**, to hear you.
- **Accessibility**, to open Skydive and switch it to voice. Click **Enable** and a small floating window lets you drag the Wake Dive icon straight into System Settings.
- **Speech Recognition** (optional), for the on-device double-check.
- **Local Network** (optional), if you use more than one Mac.

You'll see the standard orange mic indicator in the menu bar whenever Wake Dive is listening. That's macOS doing its job.

<details>
<summary><strong>Build from source (signing, custom models, releases)</strong></summary>

Install Blood 0.0.21 and Xcode Command Line Tools (`swift`). From this checkout, run the following commands.

```bash
./scripts/build_app.sh --install
open /Applications/WakeDive.app
```

- To keep the existing Accessibility grant, use the same signing identity as your installed copy. Set `CODESIGN_ID` and `CODESIGN_KEYCHAIN` before building.
- If you installed Blood through a symlink, set `BLOOD_ROOT` to the directory containing its license notices.
- This backend currently supports the original Hey Skydive weights only. Different weights require a matching model reader and tests.
- `scripts/release.sh` builds a signed, notarized `.dmg` locally. Add `--publish` to upload it to GitHub Releases.
- On macOS 27 with only Command Line Tools, `build_app.sh` handles the `MacOSX.sdk` fallback for you.

</details>

## How we trained the wake word

Nobody sat in a booth saying "Hey Skydive" 26,000 times. Piper did, in more than 1,000 synthetic voices. We added 16,000 hard negatives built from 187 phrases that sound a bit too close, plus 26,000 clips of everyday speech from 12,000 phrases. Then we mixed in room reverb, music, and noise, and trained a [microWakeWord](https://github.com/kahrendt/microWakeWord) v2 model (`MixedNet`, INT8) for 40,000 steps.

- **Everyday speech:** `0` false positives across 6 phase-hours at `0.96` (2 hours of held-out audio, tested at all 3 frame alignments).
- **Noisy dinner parties (DiPCo):** `95.12%` recall at `0.00` false accepts/hr at `0.98`, or `96.46%` at `0.375`/hr at `0.93`.
- **macOS voices it had never heard:** `37/40` recall with `0/30` false positives. The 3 misses are legacy robotic formant voices.

The full evaluation is in the [model card](Models/MODEL_CARD.md), and the scripts to train your own are in [`training/`](training/).

## Credits

Thank you to **[CoreWeave](https://www.coreweave.com/)** for the GPUs. The whole run took about 58 minutes on an RTX PRO 6000 Blackwell sandbox.

Built as part of **[The Forge](https://thursdai.news/forge)**.

## License

- **App and training scripts:** [Apache-2.0](LICENSE), including Apache-2.0 / BSD-3-Clause TFLite Micro frontend components.
- **Voice Match model (optional):** Apache-2.0, converted from [3D-Speaker](https://github.com/modelscope/3D-Speaker) `CAM++` (VoxCeleb).
- **Wake-word weights (`Models/hey_skydive.tflite`):** non-commercial personal use only. See the [model card](Models/MODEL_CARD.md).

*Wake Dive is an independent project and is not affiliated with or endorsed by OpenAI.*
