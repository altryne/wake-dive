<p align="center">
  <img src="assets/icon.png" width="96" height="96" alt="Wake Dive icon">
</p>

<h1 align="center">Wake Dive</h1>

<p align="center">
  A tiny (<strong>5.7 MB</strong>) native macOS menu bar app that listens locally for <strong>"Hey Skydive"</strong> and wakes OpenAI Skydive straight into <strong>voice mode</strong>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-0D5BFF?style=flat-square" alt="macOS 14+ Apple Silicon">
  <img src="https://img.shields.io/badge/model-60.9%20KB%20INT8-1AB2FF?style=flat-square" alt="60.9 KB INT8 model">
  <img src="https://img.shields.io/badge/engine%20CPU-0.054%25%20of%201%20core-0A8F5B?style=flat-square" alt="0.054% CPU">
  <img src="https://img.shields.io/badge/license-Apache--2.0-555555?style=flat-square" alt="Apache-2.0">
</p>

No Python, no Electron, and no cloud calls. Everything stays on-device and is built to leave virtually no dent in your battery.

## Built for efficiency

| Metric | Result (Apple M3 Max, macOS 26.7) |
|---|---|
| Wake-word model | **60.9 KB** INT8 (`26,049` params, fits in L1 cache) |
| App bundle | **5.7 MB** native Swift + C++ |
| Wake-word engine alone | **0.054% of 1 core** (`300 s` of audio in `0.16 s`, 1,861× real-time) |
| Live mic (`4096`-frame buffer, default) | **0.48% of 1 core**, `11.6 Hz` wakeups, `19.4 MB` RSS (`wakedive-cli`) |
| Live mic (`512`-frame macOS default, reference model) | `0.92%` of 1 core, `93.7 Hz` wakeups |

Why it stays so light:

- **8× fewer audio wakeups:** Reads straight from CoreAudio in `4096`-frame bursts (`11.6 Hz` instead of macOS's default `93.7 Hz`), keeping the real-time audio callback lock-free and allocation-free.
- **Single-threaded on efficiency cores:** Runs `libtensorflowlite_c` on 1 thread with no background threadpool, scheduled on a `.utility` queue. Because continuous inference uses only `0.054%` of a core, the optional silence gate defaults to off so quiet wakes are never clipped.
- **Zero idle UI or polling:** No Dock icon, no background timers, and the live level meter only updates while the popover is open.
- **Closes the mic while Skydive is talking:** Listens to CoreAudio state events to drop to `0%` audio CPU the moment Skydive starts voice input, then automatically resumes listening when Skydive disconnects. Also pauses during Mac sleep (and optionally whenever another app uses your mic).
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

On first launch, allow **Microphone** access, then click **Enable** for **Accessibility** in the Wake Dive popover so it can trigger Skydive (`⌃Space`, plus `⌘D` if Skydive opens in typing mode). You can customize shortcuts, switch to an Apple Shortcut or shell command, tune sensitivity, or load a different `microWakeWord` v2 model from the popover.

*(macOS shows the standard orange menu bar indicator while Wake Dive is actively listening.)*

## How the model was trained

The bundled `60.9 KB` model ([Models/hey_skydive.tflite](Models/hey_skydive.tflite)) was trained with [microWakeWord](https://github.com/kahrendt/microWakeWord) v2 (`MixedNet`, quantized to INT8) on **26,000** synthetic `"Hey Skydive"` clips generated with Piper across 1,000+ US, UK, and multi-accent voices plus **12,000** hard negatives across 40 similar-sounding phrases. Those clips were augmented with room reverb, music, and everyday background noise, then trained for 25,000 steps against hours of ambient speech and noise.

At the default `0.96` threshold it gets **95.35% recall at 0.00 false accepts/hr** on the noisy streaming test set, and **39/40 recall with 0/30 false positives** on unseen macOS voices. See [Models/MODEL_CARD.md](Models/MODEL_CARD.md) for the full ROC table and details, or run the scripts in `training/` to train your own.

## Credits

Huge thanks to **[CoreWeave](https://www.coreweave.com/)** for the GPUs. The full training run (data generation, augmentation, training, and quantization) took about 28 minutes on a CoreWeave RTX PRO 6000 Blackwell sandbox.

Built as part of **[The Forge](https://thursdai.news/forge)**.

## License

The app and training scripts are licensed under [Apache-2.0](LICENSE) (bundling Apache-2.0 / BSD-3-Clause TFLite Micro components). The pretrained `Models/hey_skydive.tflite` weights are for non-commercial personal use only; see [Models/MODEL_CARD.md](Models/MODEL_CARD.md) for details.

*Wake Dive is an independent project and is not affiliated with or endorsed by OpenAI.*
