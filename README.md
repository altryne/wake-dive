<p align="center">
  <img src="assets/icon.png" width="96" height="96" alt="Wake Dive icon">
</p>

<h1 align="center">Wake Dive</h1>

<p align="center">
  <strong>A wake word for OpenAI Skydive.</strong><br>
  Say “Hey Skydive” to start a voice conversation. If Skydive disconnects, say it again.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-232023?style=flat-square" alt="macOS 14+ on Apple Silicon">
  <img src="https://img.shields.io/badge/Windows-x64-232023?style=flat-square" alt="Windows x64">
  <img src="https://img.shields.io/badge/model-60.9%20KB%20INT8-dc1f3a?style=flat-square" alt="Wake-word model: 60.9 KB INT8">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square" alt="License: Apache-2.0"></a>
</p>

Wake Dive recognizes the phrase on your computer without uploading audio. With **Voice Match** on, it also checks whether the voice sounds like yours. Once voice mode starts, Skydive handles the microphone and screen sharing.

## Get Wake Dive

- **Mac** · [Download the signed Mac app](https://github.com/altryne/wake-dive/releases/download/v0.1.0/WakeDive-0.1.0-arm64.dmg) for Apple Silicon, or [see installation instructions](#install-the-mac-release).
- **Windows** · [Build the Windows preview](#try-wake-dive-05) for x64. It runs in the system tray.
- **Mac and PC together** · [Use version 0.5 on both](#try-wake-dive-05) so they can decide which computer should answer.

## Try Wake Dive 0.5

The [0.5 preview](https://github.com/altryne/wake-dive/pull/1) adds Windows support and a shared wake word engine. You’ll need to build it from source.

```sh
git clone --branch windows-blood https://github.com/altryne/wake-dive.git
cd wake-dive
```

**Windows x64** · Run `cd windows`, then follow the [Windows build instructions](https://github.com/altryne/wake-dive/blob/7ea6113987613d5cb0aeb3321c99bf1f08840a7f/windows/README.md#build-from-source). Choose **Train my voice** and record three samples. Use **Test locally** to try the wake word before enabling **Voice + screen sharing**.

**macOS 14+ on Apple Silicon** · Install [Blood 0.0.21](https://github.com/anomalyco/blood/releases/tag/v0.0.21) and Xcode Command Line Tools. Run `bash scripts/build_app.sh`, then `open build/WakeDive.app`. In the menu bar, choose **Set up…** under **Voice Match** to teach it your voice.

### Which computer answers?

If your Mac and PC can both hear you, turn on **Coordinate across devices on LAN** on the Mac and **Coordinate on my network** on the PC. Wake Dive uses recent mouse and keyboard activity to favor the computer you’re using. They share recent activity times and sound levels over your local network. Audio and voiceprints stay on each device.

## How fast is the wake word engine?

The wake word model is just **60.9 KB**. The Windows and Mac apps in version 0.5 run it with the same engine, written in [Blood](https://github.com/anomalyco/blood).

On an M4 Mac mini, the Blood engine processed 50 minutes of synthetic audio in **218 ms**. The original C++ engine took **336 ms**. That’s **35.2% less processing time** in the offline test. The test measures the wake word engine alone.

[![Three tries to beat C++. Wake Dive went from 111.06 to 4.36 milliseconds of processing per minute of audio on the M4.](https://raw.githubusercontent.com/altryne/wake-dive/7ea6113987613d5cb0aeb3321c99bf1f08840a7f/assets/blood-three-passes.gif)](https://github.com/altryne/wake-dive/blob/7ea6113987613d5cb0aeb3321c99bf1f08840a7f/BLOOD.md)

[How we got there in three tries](https://github.com/altryne/wake-dive/blob/7ea6113987613d5cb0aeb3321c99bf1f08840a7f/BLOOD.md) · [Benchmark results and test setup](https://github.com/altryne/wake-dive/blob/7ea6113987613d5cb0aeb3321c99bf1f08840a7f/BENCHMARK.md)

## Install the Mac release

[Download Wake Dive 0.1.0 for Apple Silicon](https://github.com/altryne/wake-dive/releases/download/v0.1.0/WakeDive-0.1.0-arm64.dmg) (macOS 14 or later, signed and notarized). Open the disk image, drag **Wake Dive** into **Applications**, then launch it. You’ll find it in the menu bar. [ZIP and checksums](https://github.com/altryne/wake-dive/releases/tag/v0.1.0) are also available.

Allow **Microphone** so Wake Dive can hear you and **Accessibility** so it can press Skydive’s voice button. macOS shows an orange dot while the microphone is in use. **Speech Recognition** adds an optional on-device check of the phrase. **Local Network** lets nearby computers coordinate.

<details>
<summary><strong>How the published Mac version works</strong></summary>

### Resource use on macOS

The published Mac app runs a `26,049`-parameter model on an ARM64 NEON engine (`vdotq_s32`). Apple Accelerate (`vDSP`) handles the audio math. There's no Python, Electron, or TFLite runtime.

| | |
|---|---|
| **App bundle** | `~3.1 MB`, native Swift + C++, zero third-party runtime dylibs |
| **Wake-word model** | `60.9 KB` INT8 |
| **Engine alone, M4** | **`0.016%` of 1 core** (`0.049 s` for 300 s of audio, 6,122× real-time) |
| **Engine alone, M3 Max P-core** | **`0.020%` of 1 core** (`0.060 s`, 5,017× real-time) |
| **Engine alone, M3 Max E-core** | **`0.088%` of 1 core** (`0.264 s`) |
| **Live mic, end to end, M3 Max** | **`0.25%` of 1 core** (`0.15%` user + `0.10%` kernel), `11.7 Hz` wakeups, `19.7 MB` RSS |
| *Baseline: macOS default `512`-frame buffer* | *`0.92%` of 1 core, `93.7 Hz` wakeups* |

<sub>Engine runs cover 10,000 inferences. Live mic was measured with <code>wakedive-cli</code> over 10 s, ungated, with a <code>4096</code>-frame buffer. The baseline comes from an earlier <code>wakedive-cli</code> check.</sub>

### Voice Match and wake detection

**Voice Match (optional)** helps filter out other speakers. Click **Set up…** and record the phrase five times. It can sometimes accept another voice or a recording of yours.

- It uses [3D-Speaker](https://github.com/modelscope/3D-Speaker)'s `CAM++` Core ML model (INT8 weights, FP32 compute), a one-time `6.55 MB` download from the [`models-v1`](https://github.com/altryne/wake-dive/releases/tag/models-v1) release, verified by SHA-256.
- Matching takes `~3-6 ms` on CPU (`4.1 ms` on M4), alongside the speech check. It loads only when needed and uses `0%` CPU at idle.
- If the voice doesn't match, nothing opens. Your voiceprint stays in `~/Library/Application Support/WakeDive/voiceprint.json`, readable only by your user (`0600`).

**Few false wakes.** The model trained against 16,000 deliberately confusing clips and had `0` false positives across 6 phase-hours of held-out speech at the `0.96` threshold. If you allow Speech Recognition, Apple's on-device `SFSpeechRecognizer` double-checks each hit. That lets the threshold drop to `0.90` for easier detection, and it costs nothing while idle. If macOS Dictation is disabled, the threshold goes back to `0.96`.

**No stray shortcuts.** Skydive might be in typing mode, or parked on its disconnected `"Control computer"` pill. Wake Dive presses Skydive's own voice button through Accessibility. If that fails, it sends `⌘D` to Skydive's process only, so it never bookmarks a browser tab. Then it checks CoreAudio and Accessibility for signs that voice mode is live.

**The right Mac answers.** Have a laptop and a Mac mini in the same room? The one with keyboard or mouse input in the last 30 minutes (configurable) triggers right away. A dormant Mac first does a `250 ms` UDP check on your local network. There's no network traffic between wakes.

**Closed when you're away.** The mic shuts off completely (`0%` audio CPU) when your Mac sleeps, or when the display is off, locked, or switched away.

**Local detection.** Wake Dive processes audio on the device. After activation, Skydive handles microphone and screen sharing.

### Microphone and menu bar

- **Plays nice with other apps.** The mic closes while Skydive talks or another app is recording. Dictation apps like Hex that keep the mic warm get a one-click **Ignore**, and Codex's `com.openai.codex.system-audio-spectrum` is ignored automatically.
- **Leaves your AirPods in full stereo.** It listens on the built-in mic, or on a Mac mini, your default non-Bluetooth external mic.
- **Wakes the CPU less often.** Audio arrives in `~85 ms` bursts (`4096` frames at 48 kHz, scaled to `1024` at 16 kHz for USB webcams). The callback is lock-free, and one efficiency-core worker does the rest.
- **Can skip silence.** An optional gate keeps a `0.85 s` pre-roll so your first syllable survives. It's off by default because listening is already so cheap.
- **Has almost no UI.** No Dock icon, no idle timers. The level meter only updates while the popover is open.

</details>

<details>
<summary><strong>Build the Mac app from the main branch</strong></summary>

Requires Xcode Command Line Tools (`swift`).

```bash
git clone --branch main https://github.com/altryne/wake-dive.git && cd wake-dive
./scripts/build_app.sh --install
open /Applications/WakeDive.app
```

- Set `CODESIGN_ID` and `CODESIGN_KEYCHAIN` to sign with your own identity, so Accessibility stays approved across rebuilds.
- Set `BUNDLE_TFLITE=1` only if you're bringing a custom non-MixedNet `.tflite` model.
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
