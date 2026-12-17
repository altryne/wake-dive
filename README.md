<img src="assets/icon.svg" width="64" height="64" alt="Wake Dive icon">

# Wake Dive

A tiny, native macOS menu bar app that listens locally for **"Hey Skydive"** and wakes OpenAI's **Skydive** (inside Codex / ChatGPT for macOS) directly into **voice mode** — using a **~60 KB INT8** streaming wake-word model (`microWakeWord` v2) and a CoreAudio HAL 4096-frame capture loop tuned for minimal power draw on Apple Silicon.

Audio is processed 100% on-device. No Python runtime, no Electron, no network calls, and no cloud API keys.

---

## Why `microWakeWord` v2 (and how macOS power & the orange mic dot actually work)

### 1. Can a Mac app hook into Apple's "Hey Siri" to avoid the orange mic dot?

**No — there is no public or sanctioned macOS API for this.**

- **"Hey Siri" (`com.apple.CoreSpeech`)** runs stage-1 detection on Apple Silicon's **Always-On Processor (AOP)** / VoiceTrigger hardware stream via private, SIP-protected entitlements. (You can observe this empirically on macOS: `kAudioProcessPropertyIsRunningInput` reports `com.apple.CoreSpeech` as `in=1` even while `kAudioDevicePropertyDeviceIsRunningSomewhere` on `MacBook Pro Microphone` is `0`.)
- **Any user-space audio capture** — including Apple's own **Accessibility → Vocal Shortcuts** (macOS 15+) and any third-party app — must read from `coreaudiod` and **always displays the orange microphone indicator** in the menu bar.
- **Alternative if you strictly want zero orange dot:** Create an Apple Shortcut named `Skydive` that triggers Skydive and say **"Hey Siri, Skydive"** (uses Apple's AOP, 0% extra app CPU, no persistent orange dot — at the cost of a two-step phrase and Siri's latency).
- **Alternative built into macOS (still shows orange dot):** *System Settings → Accessibility → Vocal Shortcuts* lets you bind a custom spoken phrase to an Apple Shortcut, but keeps the orange indicator permanently lit under Accessibility, adds higher latency, and doesn't auto-pause when Skydive takes over the mic.

### 2. Lowest-power open-source trainable wake word engine

| Engine | Model size | Runtime | Open-source & custom-trainable | Relative compute |
|---|---|---|---|---|
| **microWakeWord v2 (`MixedNet`, INT8)** *(used here)* | **60.9 KB** | Native C/C++ microfrontend + `libtensorflowlite_c` (1 thread) | Yes (Apache-2.0) | **Lowest** (~3–10 MMACs/s; **0.054% of 1 core** on M3 Max) |
| **openWakeWord** | ~2.5 MB (3 ONNX models) | ONNX Runtime / CoreML | Yes (Apache-2.0) | ~20–50× higher compute (runs frozen speech embedding every 80 ms) |
| **sherpa-onnx KWS** | ~3–15 MB | ONNX Runtime C++ | Yes (Apache-2.0) | Moderate (streaming transducer/Zipformer) |
| **Picovoice Porcupine** | Tiny | Closed-source C binary | Proprietary / commercial license | Very low, but not open-source |

### 3. macOS-specific power & audio traps solved by Wake Dive

On macOS, the **#1 power cost** of an always-on wake-word app is `coreaudiod` wakeups — not the neural network:

- **4096-frame AUHAL buffer (8× fewer wakeups):** Default macOS mic capture uses 512 frames at 48 kHz (**93.7 Hz** IOProc wakeups). Wake Dive requests **4096 frames** (**11.6 Hz**, 85.3 ms per burst), cutting app CPU more than in half and kernel `sys` time by >4×, with zero dropped samples and ~85 ms latency overhead.
- **Single-threaded TFLite on `.utility` QoS (E-cores):** Passes `TfLiteInterpreterOptionsSetNumThreads(1)` so TFLite does not spin up an XNNPACK threadpool on a ~60 KB model that fits inside L1 cache.
- **Zero-allocation real-time audio path:** The CoreAudio AUHAL IOProc copies into a pre-allocated lock-free SPSC ring buffer and wakes the `.utility` serial queue via `DispatchSourceUserDataAdd` — zero locks, allocations, or ML work on the real-time thread.
- **Zero idle UI work:** `LSUIElement` menu bar app with no timers. The live audio level / probability meter only emits main-thread updates while the popover is open.
- **Preserves AirPods stereo audio (no Bluetooth HFP downgrade):** Opening a Bluetooth microphone drops AirPods from high-quality A2DP stereo to 16 kHz mono SCO/HFP. Wake Dive defaults to **Built-in Mic** (and skips Continuity Camera iPhone mics), while letting you override it to System Default or any specific microphone.
- **Auto-pauses when Skydive is talking (and resumes on disconnect):** Uses macOS 14.2+'s event-driven CoreAudio process API (`kAudioHardwarePropertyProcessObjectList` + `kAudioProcessPropertyIsRunningInput`, zero polling) to watch `com.openai.sky.dive`. When Skydive connects in voice mode, Wake Dive closes its mic and drops to 0% audio CPU; when Skydive disconnects, Wake Dive automatically resumes listening after 0.7 s. (Optionally also pauses whenever another app like Zoom, OBS, or Descript uses the mic.)
- **Sleep / wake & device-change aware:** Stops cleanly on `willSleepNotification`, resumes after `didWakeNotification`, and automatically rebinds when microphones are plugged in or removed.

---

## Measured Footprint (Apple M3 Max, macOS 26.7)

Measured with `wakedive-cli` (release build, native `MacBook Pro Microphone` at 48 kHz, fast 15-tap anti-aliasing 3:1 FIR decimation to 16 kHz, 1-thread `libtensorflowlite_c`):

| Benchmark | CPU (% of 1 core) | Kernel `sys` (8 s) | IOProc wakeups | RSS |
|---|---:|---:|---:|---:|
| Offline engine (`hey_skydive.tflite`, 300 s / 10,000 inferences) | **0.054%** (0.161 s total, 1,861× RT) | — | — | — |
| Live mic, **4096 frames** (default, `hey_skydive.tflite`) | **0.48%** | **0.009 s** | **11.6 Hz** | **19.4 MB** |
| Live mic, **512 frames** (macOS default, reference `okay_nabu`) | 0.92% | 0.026 s | 93.7 Hz | 19.4 MB |

> Note: Because the continuous `micro_frontend` + INT8 MixedNet uses only **0.054%** of a single core (verified bit-exact against upstream `pymicro-wakeword` to 4 decimal places), the optional adaptive silence gate defaults to **off** so quiet `"Hey Skydive"` utterances are never clipped. You can enable it under **Power & Advanced** if desired.

---

## How Skydive Voice-Mode Triggering Works

When `"Hey Skydive"` triggers:

1. Checks CoreAudio `com.openai.sky.dive` `isRunningInput` — if Skydive is already actively listening, Wake Dive does nothing (never toggles it off mid-sentence).
2. If `Skydive.app` (`com.openai.sky.dive`) isn't running yet, launches it (checking LaunchServices, `~/.codex/skydive/Skydive.app`, and `/Applications/ChatGPT.app/Contents/Resources/Skydive.app`).
3. Releases Wake Dive's microphone stream first (80 ms gap) so Skydive's LiveKitWebRTC grabs the mic cleanly.
4. Sends the configured global Skydive hotkey (default **`⌃Space`** via `CGEvent`, customizable with an interactive key recorder in the menu bar popover).
5. Waits up to 2.2 s watching CoreAudio to verify `com.openai.sky.dive` actually started microphone input (or 0.5 s if `skydive.launcherInput` is currently `"typing"`). If Skydive opened in **typing** mode instead of voice mode (`isRunningInput` still `0`), Wake Dive sends **`⌘D`** once (Skydive's documented Voice/Typing toggle, also customizable) and re-verifies.
6. Also supports **Apple Shortcut** (`shortcuts run <name>`) and **Shell Command** (`zsh -lc <cmd>`) wake actions, plus loading any custom `microWakeWord` v2 `.json` + `.tflite` model.

---

## Install & Build

Requires **macOS 14.0+ (Apple Silicon / arm64)** and Xcode Command Line Tools (`swift`).

```bash
git clone https://github.com/altryne/wake-dive.git
cd wake-dive

# 1. Fetch & SHA-256 verify libtensorflowlite_c.dylib (from OHF-Voice/pymicro-wakeword)
./scripts/fetch_deps.sh

# 2. Build WakeDive.app (~4.8 MB) and install to /Applications/WakeDive.app
./scripts/build_app.sh --install

# 3. Launch
open /Applications/WakeDive.app
```

### First-run macOS permissions

1. **Microphone** — prompted automatically on first launch.
2. **Accessibility** — required so macOS lets Wake Dive send `⌃Space` / `⌘D` to Skydive. Click **Enable** inside the Wake Dive menu bar popover (opens *System Settings → Privacy & Security → Accessibility*).

> Tip: If you rebuild from source with ad-hoc signing (`CODESIGN_ID=-`), macOS resets the Accessibility grant when the binary hash changes. Pass your Apple Development certificate identity (`CODESIGN_ID="Apple Development: ..." ./scripts/build_app.sh --install`) to preserve TCC grants across rebuilds.

---

## Model & Evaluation (`Models/hey_skydive.tflite`)

<!-- MODEL_STATS_START -->
- **Bundle:** `Models/hey_skydive.tflite` (`62,400` bytes / `60.9 KB`, 26,049 params, full INT8 streaming `MixedNet`, `stride=3`, `sliding_window_size=5`, default `probability_cutoff=0.96`).
- **Training:** `26,000` synthetic positives (LibriTTS-R 900 speakers with SLERP + VCTK 109 speakers + ARCTIC 18 speakers) + `12,000` hard negatives across 40 confusable phrases, augmented with MIT RIR + ESC-50 + FMA, trained 25,000 steps against `kahrendt/microwakeword` (`speech`, `dinner_party`, `no_speech`) on a CoreWeave RTX PRO 6000 Blackwell sandbox (best checkpoint at step 22,000: `98.86%` val accuracy, `98.83%` val recall, `99.50%` val precision, `98.51%` average viable recall).
- **Streaming quantized TFLite ROC (held-out `testing` + DiPCo `testing_ambient`):** **`95.35%` recall** (`FRR = 0.0465`) at **`0.000` false accepts/hr** at the default cutoff `0.96` (`96.54%` recall at `0.375` FA/hr at `0.92`).
- **Unseen OOD test (macOS `say`, 20 US/UK/AU/IE/IN voices × 2 speeds + 30 hard negatives):** **`39/40` recall (`97.5%`)**, **`0/30` hard-negative false positives** at `0.96`.
- See [Models/MODEL_CARD.md](Models/MODEL_CARD.md) for the full ROC table, SHA-256, and non-commercial dataset license notes.
<!-- MODEL_STATS_END -->

### Re-training on a CoreWeave GPU sandbox

```bash
# Uses local .env.local (chmod 600) with THURSDAI_WANDB_API_KEY / WANDB_API_KEY / CWSANDBOX_API_KEY
# Keys stay strictly on the local controller and are never logged or sent into the sandbox.
python3 training/train_coreweave.py --env-file /path/to/.env.local --name heyskydive-v1
```

Or run `training/remote_train.sh` directly on any Linux x86_64 GPU machine.

### CLI testing & benchmarking

```bash
# List detected microphones
.build/release/wakedive-cli devices

# Score WAV files against the wake word model
.build/release/wakedive-cli score --model Models/hey_skydive.json clip1.wav clip2.wav

# Benchmark offline inference speed
.build/release/wakedive-cli bench --model Models/hey_skydive.json --seconds 300 --threads 1

# Benchmark live microphone capture CPU, RSS, and IOProc wakeup rate
.build/release/wakedive-cli bench-mic --model Models/hey_skydive.json --seconds 10 --buffer 4096 --no-gate
```

---

## License

- **App & training scripts:** [Apache-2.0](LICENSE)
- **Bundled TFLite Micro audio frontend (`Vendor/CMicroFrontend`):** Apache-2.0 / BSD-3-Clause (from `rhasspy/pymicro-features` v2.0.2)
- **`libtensorflowlite_c.dylib`:** Apache-2.0 (from `OHF-Voice/pymicro-wakeword`)
- **Pretrained `Models/hey_skydive.tflite` weights:** Non-commercial personal use (trained with `kahrendt/microwakeword` background datasets licensed under CC-BY-NC-4.0, plus ESC-50 and FMA).
