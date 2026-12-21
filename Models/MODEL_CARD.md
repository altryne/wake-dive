# Model Card: `hey_skydive.tflite`

- **Wake phrase:** `"Hey Skydive"` (English)
- **Format:** `microWakeWord` v2 quantized streaming TFLite (`stream_state_internal_quant.tflite`)
- **Architecture:** `MixedNet` (`first_conv_filters=32`, `first_conv_kernel_size=5`, `pointwise_filters=[64,64,64,64]`, `mixconv_kernel_sizes=[[5],[7,11],[9,15],[23]]`, `stride=3`, 26,049 parameters)
- **Quantization:** Full INT8 weights & input (`INT8`), `UINT8` output, quantized internal streaming variable tensors
- **File size:** `62,400` bytes (`60.9 KB`)
- **SHA-256:** `8785c43b84504db8444e8c79ad035d94fd16240daae692d21307ffeaaa463276`
- **Audio frontend:** TensorFlow Lite Micro audio frontend — 16 kHz mono, 30 ms window, 10 ms step, 40 mel filterbank channels (125–7500 Hz), PCAN gain control + noise reduction + log scale
- **Default runtime settings (`hey_skydive.json`):** `probability_cutoff = 0.96`, `sliding_window_size = 5`, `feature_step_size = 10`
- **Trained:** 2026-12-18 (UTC) via `training/remote_train.sh` on a CoreWeave RTX PRO 6000 Blackwell sandbox (`heyskydive-v6`, ~58 minutes end-to-end; 40,000 steps `[15000, 15000, 10000]`, LR `[1e-3, 5e-4, 1.5e-4]`, negative class weight `[30, 50, 80]`, SpecAugment enabled; best checkpoint selected by `average_viable_recall` at step 32,000: `98.33%`, accuracy `99.15%`, recall `99.06%`, precision `99.57%`, AUC `0.99934`, loss `0.00841`)

## Training Data

- **Positives (26,000 synthetic clips, 80/10/10 split, 2× training augmentation × 10 slide frames):**
  - 20,000 via `piper-sample-generator` `en_US-libritts_r-medium.pt` (900 speakers, SLERP blending, varied speaking speeds `0.75–1.30`, `"hey skydive."` / `"hey sky dive."` / `"hey, skydive."`)
  - 4,000 via `en_GB-vctk-medium.onnx` (109 multi-accent UK/international speakers)
  - 2,000 via `en_US-arctic-medium.onnx` (18 multi-accent speakers)
- **Adversarial / hard negatives (16,000 synthetic clips across 187 confusable phrases, 80/10/10 split):**
  - 14,000 LibriTTS-R + 1,000 VCTK + 1,000 ARCTIC (balancing multi-accent ONNX voices across both positives and negatives so accent is not a positive shortcut).
  - Covers direct sub-phrases (`"skydive"`, `"skydiver"`, `"skydiving"`, `"hey sky"`, `"hey skype"`, `"hey siri"`, `"hey dive"`), phonetic rhymes (`"high dive"`, `"hey side quest"`, `"hey style guide"`, `"hey spider man"`, `"hey slide over"`, `"hey driver"`, `"stay alive"`), assistant triggers (`"hey codex"`, `"hey claude"`, `"hey gemini"`), and conversational false positives mined from earlier speech evaluation (`"this kind of"`, `"instead of asking"`, `"based on it"`, `"a common problem"`, etc.).
- **General everyday negatives (26,000 synthetic clips, training split):**
  - 24,000 LibriTTS-R + 1,000 VCTK + 1,000 ARCTIC generated from 12,000 unique 2–6 word conversational English phrases sampled from `go_emotions` and `wikitext`.
- **Augmentations:** MIT Environmental Impulse Responses (270 RIRs, `p=0.50`), ESC-50 (2,000 clips), FMA xsmall (210 clips), MUSAN music (660) and noise (930), SNR `-3` to `+25 dB` (positives, `p=0.80`) / `-5` to `+25 dB` (negatives, `p=0.85`), 7-band parametric EQ, tanh distortion, pitch shift, band-stop filter, colored noise, and gain.
- **Precomputed & sliced ambient negatives:** `kahrendt/microwakeword` (`speech`, `dinner_party`, `no_speech`, plus `dinner_party_eval` / DiPCo strictly for validation/testing), plus **MUSAN** (426 speech, 660 music, 930 noise downloaded; 1,500 randomly sampled WAVs sliced into 6 s windows stepped every 5 s with 10 ms features for training).

## Evaluation

### 1. Streaming Quantized TFLite ROC (`testing` + `testing_ambient` DiPCo)

`sliding_window_length = 5`, `ignore_slices_after_accept = 25`, partial AUC (≤ 2 FA/hr) = **`0.05082`** (improved from `0.05310` in v5):

| Cutoff | False Rejection Rate (FRR) | Recall | Ambient False Accepts / hr (FAPH) |
|---:|---:|---:|---:|
| 0.98 | 0.0488 | 95.12% | 0.000 |
| 0.93 | 0.0354 | 96.46% | 0.375 |
| 0.89 | 0.0285 | 97.15% | 0.562 |
| 0.87 | 0.0262 | 97.38% | 0.750 |
| 0.84 | 0.0227 | 97.73% | 0.937 |
| 0.83 | 0.0219 | 97.81% | 1.125 |
| 0.78 | 0.0177 | 98.23% | 1.500 |
| 0.75 | 0.0165 | 98.35% | 1.687 |
| 0.64 | 0.0138 | 98.62% | 1.875 |
| 0.64 | 0.0131 | 98.69% | 2.000 |

*(The default `0.96` cutoff sits between `0.93` and `0.98`.)*

### 2. Held-Out Real Conversational Speech (Stage 1 Alone)

2 hours of held-out multi-speaker English podcast audio evaluated across all three `stride=3` frame alignments (**6 phase-hours** total, `sliding_window_size = 5`, without the optional Stage-2 on-device speech verifier):

- At default **`cutoff = 0.96`**: **0 / 6 phase-hours (`0.00` FA/hr)** — down from **22 / 6 (`3.67` FA/hr)** in v5.
- Remains **0 / 6 (`0.00` FA/hr)** across every tested cutoff from `0.94` to `0.98` (`1 / 6` = `0.17` FA/hr at `0.90`).
- Highest sliding-window mean across all 12 runs: **`0.9297`** (down from `0.9961` in v5).

### 3. Unseen Out-of-Distribution Test (macOS `say`, never seen in training)

40 positive clips (`"Hey Skydive"` across 20 US/UK/AU/IE/IN voices × normal & fast speed) + 30 adversarial/casual negative sentences (`sliding_window_size = 5`, verified bit-exact between `wakedive-cli` and upstream `pymicro-wakeword` to 4 decimal places):

- At default **`cutoff = 0.96`** (and across `0.90–0.98`): **37/40 recall (92.5%)**, **0/30 hard-negative false positives (0.0%)**.
- All 37 detected positives score `≥ 0.9828`; the 3 misses are legacy robotic formant/Eloquence voices (`Rocko (English (UK))` normal `0.0180` / fast `0.3937`, `Ralph` normal `0.7766`).
- Highest-scoring hard negatives: `"Hey Skype call mom"` (`0.8195`), `"Hey sky what is up"` (`0.7086`), `"Hey side quest"` (`0.5531`), `"Hey style guide"` (`0.2953`), `"I went skydiving yesterday"` (`0.2305`), `"Skydive is awesome"` (`0.0375`), `"Hey spider man"` (`0.0320`, down from `0.9500` in v5).

## Performance & Parity

- **Apple M3 Max — native ARM64 NEON `MixedNet` + `vDSP` FFT (default, zero TFLite dylib):** 300 s of audio (10,000 inferences) in `0.0598 s` on a P-core (`RTF = 0.000199`, **0.020% of 1 core**, 5,017× real-time) and `0.2637 s` on an E-core (`0.088%` of 1 core).
- **Apple M4 — native ARM64 NEON `MixedNet` + `vDSP` FFT:** 300 s of audio in `0.0490 s` (`RTF = 0.000163`, **0.016% of 1 core**, 6,122× real-time).
- **Apple M3 Max — live mic (`4096`-frame AUHAL, 48 kHz → 16 kHz `vDSP_desamp` 23-tap FIR, continuous ungated, 10 s `wakedive-cli bench-mic`):** `0.25%` CPU (`0.15%` user + `0.10%` kernel), `19.7 MB` RSS, `11.7 Hz` IOProc wakeups, `0` dropped samples.
- **Native parity vs. reference `pymicro-wakeword` / `libtensorflowlite_c`:** The `vDSP` float32 FFT + NEON `MixedNet` path matches the same detection counts at `cutoff = 0.96` (`37/40` OOD pos, `0/30` OOD neg, `0/4` across the 2 hours of held-out speech); individual `NEON` vs. `TFLite` probabilities agree within `±1` quantized `int8` output logit step (verified in `testNativeNEONMatchesTFLiteInterpreter`).

## Limitations & License

- Trained entirely on synthetic positives; if a specific speaker's voice triggers inconsistently in a noisy room, lower the **Detection threshold** slider slightly in Wake Dive's menu bar popover (e.g. `0.88–0.94`) or re-train with a few real voice recordings mixed in.
- Because `kahrendt/microwakeword` negative spectrogram packs are licensed under **CC-BY-NC-4.0** (and training mixes MUSAN, ESC-50, and FMA), these **trained weights (`hey_skydive.tflite`) are for non-commercial personal use only**. The Wake Dive application code and training scripts are Apache-2.0.

---

# Optional Model: Voice Match (`speaker_id_campplus_int8.mlpackage.zip`)

Downloaded on demand from the [`models-v1`](https://github.com/altryne/wake-dive/releases/tag/models-v1) GitHub release only when a user clicks **Voice Match → Set up…** (or runs `wakedive-cli voice-fetch`), compiled on-device to `~/Library/Application Support/WakeDive/Models/speaker_id.mlmodelc` via `MLModel.compileModel(at:)`.

- **Source:** [3D-Speaker](https://github.com/modelscope/3D-Speaker) `iic/speech_campplus_sv_en_voxceleb_16k` (Alibaba Tongyi Lab, `CAM++`, 7.18M params, 512-d embedding)
- **Format:** Core ML `mlprogram` (macOS 14+), INT8 per-channel symmetric linear weight quantization, FP32 compute, dynamic input `[1, T, 80]` with `T ∈ [24, 200]` (`0.24–2.00 s` at 100 Hz; exact single-segment `CAM++` pooling since post-TDNN length `≤ 100`)
- **Archive size:** `6,873,441` bytes (`6.55 MB` zipped)
- **SHA-256:** `7aa73b2e6a58217ff6438975425469c053b4547c7a0a2fec4067a42352015acd`
- **Frontend:** `KaldiFbank` (`vDSP`-accelerated 80-bin Kaldi log-mel filterbank, 16 kHz, 25 ms Povey window, 10 ms hop, `preemph = 0.97`, DC removal, `snip_edges = false`, 20–8000 Hz, per-utterance CMN). Matches `kaldi-native-fbank` to `RMSE = 9.97e-6` (`max_abs_diff = 4.22e-4`); Core ML embedding matches Python reference to `cosine = 1.0000000` (`max_abs_diff = 4.53e-7`).
- **Latency (`.cpuOnly`):** On M3 Max, `3.2 ms` for a `0.92 s` wake phrase (`5.0–5.8 ms` for `2.0 s` clips), warm (`~342 ms` cold load + first inference). On M4, `4.1 ms` warm for a `1.0 s` clip (`~134 ms` cached cold load + first inference). Lazy-loaded on first wake/enroll, `0%` idle CPU.
- **Default threshold:** `0.34` (L2-normalized centroid cosine similarity; uses `max(overallCentroid, deviceCentroid)` when `≥ 3` samples exist for the active microphone alongside other mics). Calibrated on 1.0 s held-out single-speaker slices (5-clip enrollment: `min 0.415`, `p10 0.530`, `median 0.600`; `0.75 s`: `min 0.404`, `median 0.555`) vs. 40 unseen macOS `say` voices saying `"Hey Skydive"` (`max 0.129`, `0.286` separation gap) and public `sherpa-onnx` reference speakers (same `0.678–0.746` vs. different `-0.028–0.206`).
- **License:** Apache-2.0 (per upstream 3D-Speaker repository).
