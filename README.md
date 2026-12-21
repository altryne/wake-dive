<p align="center">
  <img src="assets/icon.png" width="96" height="96" alt="Wake Dive icon">
</p>

<h1 align="center">Wake Dive</h1>

<p align="center">
  A tiny (<strong>6.1 MB</strong>) native macOS menu bar app that listens locally for <strong>"Hey Skydive"</strong> and wakes OpenAI Skydive straight into <strong>voice mode</strong>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-0D5BFF?style=flat-square" alt="macOS 14+ Apple Silicon">
  <img src="https://img.shields.io/badge/model-60.9%20KB%20INT8-1AB2FF?style=flat-square" alt="60.9 KB INT8 model">
  <img src="https://img.shields.io/badge/engine%20CPU-0.033%25%20of%201%20core-0A8F5B?style=flat-square" alt="0.033% CPU">
  <img src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square" alt="Apache-2.0">
</p>

No Python, no Electron, and no cloud calls. Everything stays on-device and is built to leave virtually no dent in your battery.

## Built for efficiency

| Metric | Result (Apple M3 Max, macOS 26.7) |
|---|---|
| Wake-word model | **60.9 KB** INT8 (`26,049` params, fits in L1 cache) |
| App bundle | **6.1 MB** native Swift + C++ |
| Wake-word engine alone (P-core / E-core) | **0.033%** P-core (`300 s` in `0.100 s`, 2,994× RT) · **0.193%** E-core |
| Live mic (`4096`-frame buffer, 10 s, ungated) | **0.28% of 1 core**, `11.7 Hz` wakeups, `21.1 MB` RSS (`wakedive-cli`) |
| Live mic (`512`-frame macOS default, reference model) | `0.92%` of 1 core, `93.7 Hz` wakeups |

Why it stays so light:

- **8× fewer audio wakeups + Accelerate DSP:** Reads straight from CoreAudio in `~85 ms` bursts (`4096` frames / `11.7 Hz` at 48 kHz, scaled down to `1024` frames on 16 kHz USB mics to avoid extra lag), running `vDSP_desamp` resampling, `vDSP_fft_zrip` spectrogram FFTs, and hardware `sqrt` with a lock-free ring buffer.
- **Single-threaded on efficiency cores:** Runs `libtensorflowlite_c` on 1 thread with no background threadpool, scheduled on a `.utility` queue. Because continuous inference is so light, the optional silence gate defaults to off so quiet wakes are never clipped.
- **Zero-idle optional double-check:** Keeps a tiny `80 KB` rolling audio buffer and only invokes Apple's on-device `SFSpeechRecognizer` *after* the `60.9 KB` model triggers (`0%` idle CPU) to reject stray false wakes.
- **Zero idle UI or polling:** No Dock icon, no background timers, and the live level meter only updates while the popover is open.
- **Closes the mic when not in use:** Listens to CoreAudio and display/session events (zero polling) to drop to `0%` audio CPU while Skydive or another mic app (Zoom, calls, etc. — with a one-click **Ignore** for pre-warmed dictation apps) is active, during Mac sleep, or whenever your display is off/locked or switched away.
- **Multi-Mac aware (zero idle traffic):** If you run Wake Dive on both a laptop and a Mac mini with both displays awake, a Mac with keyboard/mouse activity in the last 30 minutes (configurable) triggers immediately; a dormant Mac runs a `250 ms` local-network UDP check so only the active Mac opens Skydive.
- **Keeps AirPods in stereo:** Defaults to your built-in microphone so Bluetooth headphones stay in full-quality audio instead of switching to call mode. You can pick any mic in the menu bar popover.

## Install

Requires **macOS 14.0+ (Apple Silicon)** and Xcode Command Line Tools (`swift`).

```bash
git clone https://github.com/altryne/wake-dive.git
cd wake-dive

./scripts/fetch_deps.sh
./scripts/build_app.sh --install
open /Applications/WakeDive.app
```

On first launch, allow **Microphone** access, then click **Enable** for **Accessibility** in the Wake Dive popover so it can wake Skydive and switch it directly into voice mode (via Accessibility or a PID-targeted `⌘D`, so shortcuts never leak into your browser). You can also enable the optional on-device **Speech Recognition** double-check from the popover, customize shortcuts, switch to an Apple Shortcut or shell command, tune sensitivity, or load a different `microWakeWord` v2 model.

*(macOS shows the standard orange menu bar indicator while Wake Dive is actively listening.)*

## How the model was trained

The bundled `60.9 KB` model ([Models/hey_skydive.tflite](Models/hey_skydive.tflite)) was trained with [microWakeWord](https://github.com/kahrendt/microWakeWord) v2 (`MixedNet`, quantized to INT8) on **26,000** synthetic `"Hey Skydive"` clips generated with Piper across 1,000+ US, UK, and multi-accent voices, **16,000** hard negatives across 187 confusable phrases, and **26,000** everyday conversational negatives across 12,000 phrases (with multi-accent voices balanced across positives and negatives). Clips were augmented with room reverb, music, and background noise, then trained for 40,000 steps against ambient speech, noise, and the MUSAN corpus.

At the default `0.96` threshold it logs **0 false positives across 6 phase-hours** of held-out conversational speech (2 hours tested across all three stride alignments, Stage 1 alone), **95.12% recall at 0.00 false accepts/hr** at `0.98` (`96.46%` at `0.375` FA/hr at `0.93`) on the noisy DiPCo streaming test set, and **37/40 recall with 0/30 false positives** on unseen macOS voices (the 3 misses are legacy robotic formant voices). See [Models/MODEL_CARD.md](Models/MODEL_CARD.md) for the full ROC table and details, or run the scripts in `training/` to train your own.

## Credits

Huge thanks to **[CoreWeave](https://www.coreweave.com/)** for the GPUs. The full training run (data generation, augmentation, training, and quantization) took about 58 minutes on a CoreWeave RTX PRO 6000 Blackwell sandbox.

Built as part of **[The Forge](https://thursdai.news/forge)**.

## License

The app and training scripts are licensed under [Apache-2.0](LICENSE) (bundling Apache-2.0 / BSD-3-Clause TFLite Micro components). The pretrained `Models/hey_skydive.tflite` weights are for non-commercial personal use only; see [Models/MODEL_CARD.md](Models/MODEL_CARD.md) for details.

*Wake Dive is an independent project and is not affiliated with or endorsed by OpenAI.*
