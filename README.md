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

## Download Wake Dive 0.5.1

| Platform | Download |
| --- | --- |
| Windows x64 | **[Windows ZIP](https://github.com/altryne/wake-dive/releases/download/v0.5.1/WakeDive-0.5.1-windows-x64-unsigned.zip)** (unsigned) |
| macOS 14+ on Apple Silicon | **[Mac DMG](https://github.com/altryne/wake-dive/releases/download/v0.5.1/WakeDive-0.5.1-arm64.dmg)** or [ZIP](https://github.com/altryne/wake-dive/releases/download/v0.5.1/WakeDive-0.5.1-arm64.zip) (signed and notarized) |

[Release notes and known issues](https://github.com/altryne/wake-dive/releases/tag/v0.5.1) · [SHA-256 checksums](https://github.com/altryne/wake-dive/releases/download/v0.5.1/SHA256SUMS.txt)

**Upgrading from 0.5.0?** Keep network coordination off until every computer is on 0.5.1. Then [pair your computers](#which-computer-answers) once. If you use just one computer, you can skip pairing.

## Set up Wake Dive

### Windows x64

1. Extract the entire ZIP and open `WakeDive.exe`. Keep both model files in the same folder as the app.
2. Click the waveform in the system tray. If you chose a specific microphone before 0.5.1, select it again once. For first-time setup, choose **Train my voice**. Say “Hey Skydive” once. Choose **Train again** for two more samples.
3. Choose **Test locally** and **Start listening** to try it without opening Skydive. When you’re ready, select **Voice + screen sharing** and start listening again. Approve the prompt with the account you trained. If Windows requires a different account, Wake Dive stays paused. You can still choose **Open Skydive only**. [More about Windows setup and privacy](windows/README.md).

If listening stops, right-click the tray icon and open **Listening history**. It shows the last eight status changes until you quit. Wake Dive retries a disconnected microphone automatically. If Skydive still has the mic, end the voice conversation in Skydive to free it.

### macOS 14+ on Apple Silicon

Open the disk image, drag **Wake Dive** into **Applications**, then launch it. You’ll find it in the menu bar.

Allow **Microphone** so Wake Dive can hear you and **Accessibility** so it can press Skydive’s voice button. macOS shows an orange dot while the microphone is in use. **Speech Recognition** adds an optional on-device check of the phrase. **Local Network** lets nearby computers coordinate.

Open Wake Dive in the menu bar and choose **Set up…** under **Voice Match**. Record “Hey Skydive” five times at your usual distance from the microphone.

### Which computer answers?

Wake Dive favors the computer you’ve used most recently. A paused listener, a local test or an unfinished Voice Match setup won’t take priority over a working device.

**Pair your computers once after upgrading both to 0.5.1.** Earlier versions cannot join the group.

1. Pause listening on Windows. Enable **Coordinate on my network** on the PC and **Power & Advanced → Coordinate across devices on LAN** on the Mac.
2. Choose **New key** on one computer. It copies a private group key to the clipboard. Transfer it privately to the other computer, copy it there and choose **Paste key**. Clear both clipboards afterward.
3. Resume listening. Keep both clocks synchronized. If you replace the key, paste the new one on every other device.

## Can someone else wake Skydive?

With **Voice Match** off, anyone within earshot can say the wake word. With it on, Wake Dive checks each voice against the samples you recorded on that computer. Train it separately on each device. It can miss your voice or accept another speaker or a recording of you.

Windows enables **Require Voice Match** by default. Automatic activation waits until you’ve saved three samples. Windows runs the speaker model with ONNX Runtime. macOS uses Core ML.

## How fast is the wake word engine?

The wake word model is just **60.9 KB**. The Windows and Mac apps in version 0.5 run it with the same engine, written in [Blood](https://github.com/anomalyco/blood).

In the original 0.5.0 benchmark on an M4 Mac mini, the Blood engine processed 50 minutes of synthetic audio in **218 ms**. The original C++ engine took **336 ms**. That’s **35.2% less processing time** in the offline test. The test measures the wake word engine alone.

In 0.5.1, the Mac keeps Apple’s Accelerate FFT and native INT8 dot products. Windows uses packed weights for the detector, keeps the last two seconds of voice history in a rolling buffer and skips meter updates while the panel is hidden.

[![Three tries to beat C++. Wake Dive went from 111.06 to 4.36 milliseconds of processing per minute of audio on the M4.](assets/blood-three-passes.gif)](BLOOD.md)

[How we got there in three tries](BLOOD.md) · [Benchmark results and test setup](BENCHMARK.md)

<details>
<summary><strong>How the two apps choose a device and check your voice</strong></summary>

The [shared engine](shared/) handles wake detection, speaker features, similarity scoring and device selection. On a trusted network, the apps authenticate WDV2 packets on UDP port 47891 with HMAC-SHA256. The shared key authorizes the group. Activity times, device IDs, sound levels and status are visible on the network. Audio and voiceprints stay on each device. The selection uses recent input, the loudest 100 ms of audio and a device ID to break ties. Packet loss can cause both computers to answer.

### Voice Match on Mac

- Voice Match uses [3D-Speaker](https://github.com/modelscope/3D-Speaker)'s `CAM++` Core ML model (INT8 weights, FP32 compute), a one-time `6.55 MB` download from the [`models-v1`](https://github.com/altryne/wake-dive/releases/tag/models-v1) release, verified by SHA-256.
- Matching takes `~3-6 ms` on CPU (`4.1 ms` on M4), alongside the speech check. It loads only when needed and uses `0%` CPU at idle.
- If the voice doesn't match, nothing opens. Your voiceprint stays in `~/Library/Application Support/WakeDive/voiceprint.json`, readable only by your user (`0600`).

**Few false wakes.** The model trained against 16,000 deliberately confusing clips and had `0` false positives across 6 phase-hours of held-out speech at the `0.96` threshold. If you allow Speech Recognition, Apple's on-device `SFSpeechRecognizer` double-checks each hit. That lets the threshold drop to `0.90` for easier detection, and it costs nothing while idle. If macOS Dictation is disabled, the threshold goes back to `0.96`.

**No stray shortcuts.** Skydive might be in typing mode, or parked on its disconnected `"Control computer"` pill. Wake Dive presses Skydive's own voice button through Accessibility. If that fails, it sends `⌘D` to Skydive's process only, so it never bookmarks a browser tab. Then it checks CoreAudio and Accessibility for signs that voice mode is live.

**Closed when you're away.** The mic shuts off completely (`0%` audio CPU) when your Mac sleeps, or when the display is off, locked, or switched away.

### How the Mac app stays out of your way

- **Plays nice with other apps.** The mic closes while Skydive talks or another app is recording. Dictation apps like Hex that keep the mic warm get a one-click **Ignore**, and Codex's `com.openai.codex.system-audio-spectrum` is ignored automatically.
- **Leaves your AirPods in full stereo.** It listens on the built-in mic, or on a Mac mini, your default non-Bluetooth external mic.
- **Wakes the CPU less often.** Audio arrives in `~85 ms` bursts (`4096` frames at 48 kHz, scaled to `1024` at 16 kHz for USB webcams). The microphone callback stays lock-free.
- **Can skip silence.** An optional gate keeps a `0.85 s` pre-roll so your first syllable survives. It's off by default because listening is already so cheap.
- **Has almost no UI.** No Dock icon, no idle timers. The level meter only updates while the popover is open.
- **Local false-positive logging.** For 45 seconds after an automatic wake, a **False Wake** button appears next to **Wake Skydive (Voice)** in the popover. You can also right-click the menu bar icon or open **False Positives…** under **Power & Advanced** anytime to replay the `~2.5 s` in-memory clip, tag what triggered it, add a note, and optionally save the WAV + metadata to `~/Library/Application Support/WakeDive/FalsePositives/` (`0600`). Nothing is written to disk unless you save it, and nothing is uploaded.

</details>

## Build from source

Install [Blood 0.0.21](https://github.com/anomalyco/blood/releases/tag/v0.0.21). On Windows, follow the [Windows build instructions](windows/README.md#build-from-source) from the `windows/` directory.

On macOS, install Xcode Command Line Tools. To try a local build without replacing the app in Applications, run these commands from the repository root.

```sh
bash scripts/build_app.sh
open build/WakeDive.app
```

To install the 0.5 build in Applications, run the following commands. This replaces any existing copy.

```bash
./scripts/build_app.sh --install
open /Applications/WakeDive.app
```

- To run the shared tests, use `blood test shared --release`. For Swift tests, run `bash scripts/build_blood.sh` before `swift test`.
- To keep the existing Accessibility grant, use the same signing identity as your installed copy. Set `CODESIGN_ID` and `CODESIGN_KEYCHAIN` before building.
- If you installed Blood through a symlink, set `BLOOD_ROOT` to the directory containing its license notices.
- This backend currently supports the original Hey Skydive weights only. Different weights require a matching model reader and tests.
- `scripts/release.sh` builds a signed, notarized `.dmg` locally. Add `--publish` to upload it to GitHub Releases.
- On macOS 27 with only Command Line Tools, `build_app.sh` handles the `MacOSX.sdk` fallback for you.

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
