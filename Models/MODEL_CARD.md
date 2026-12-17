# Model Card: `hey_skydive.tflite`

- **Wake phrase:** `"Hey Skydive"` (English)
- **Format:** `microWakeWord` v2 quantized streaming TFLite (`stream_state_internal_quant.tflite`)
- **Architecture:** `MixedNet` (`first_conv_filters=32`, `first_conv_kernel_size=5`, `pointwise_filters=[64,64,64,64]`, `mixconv_kernel_sizes=[[5],[7,11],[9,15],[23]]`, `stride=3`, 26,049 parameters)
- **Quantization:** Full INT8 weights & input (`INT8`), `UINT8` output, quantized internal streaming variable tensors
- **File size:** `62,400` bytes (`60.9 KB`)
- **SHA-256:** `d7f5a6e1be0585b084bad9682fdf548a613331d15397d82f41acfdc1bbb64260`
- **Audio frontend:** TensorFlow Lite Micro audio frontend — 16 kHz mono, 30 ms window, 10 ms step, 40 mel filterbank channels (125–7500 Hz), PCAN gain control + noise reduction + log scale
- **Default runtime settings (`hey_skydive.json`):** `probability_cutoff = 0.96`, `sliding_window_size = 5`, `feature_step_size = 10`
- **Trained:** 2026-12-17 via `training/remote_train.sh` on a CoreWeave RTX PRO 6000 Blackwell sandbox (`heyskydive-v5`, 25,000 steps: LR `[1e-3, 5e-4, 2e-4]`, negative class weight `[20, 25, 30]`, SpecAugment enabled; best checkpoint selected by `average_viable_recall` at step 22,000: `98.51%`)

## Training Data

- **Positives (26,000 synthetic clips, 80/10/10 split, 2× training augmentation × 10 slide frames):**
  - 20,000 via `piper-sample-generator` `en_US-libritts_r-medium.pt` (900 speakers, SLERP blending, varied speaking speeds `0.75–1.30`, `"hey skydive."` / `"hey sky dive."` / `"hey, skydive."`)
  - 4,000 via `en_GB-vctk-medium.onnx` (109 multi-accent UK/international speakers)
  - 2,000 via `en_US-arctic-medium.onnx` (18 multi-accent speakers)
- **Adversarial / hard negatives (12,000 synthetic clips across 40 confusable phrases):**
  - Includes `"skydive"`, `"sky dive"`, `"skydiver"`, `"skydiving"`, `"hey sky"`, `"hey skype"`, `"hey siri"`, `"hey dive"`, `"high dive"`, `"high five"`, `"sky drive"`, `"hey skydiver"`, `"hey guy"`, `"hey guys"`, `"hey side"`, `"hey guide"`, `"hey five"`, `"hey live"`, `"hey vibe"`, `"hey slide"`, `"hey style"`, `"hey spider"`, `"hey driver"`, `"hey codex"`, `"hey claude"`, `"hey chat"`, `"deep dive"`, `"free dive"`, `"night dive"`, `"stay alive"`, `"say hi"`, etc.
- **Augmentations:** MIT Environmental Impulse Responses (270 RIRs), ESC-50 (2,000 clips), FMA xsmall (210 clips), SNR `-3` to `+15 dB` (positives) / `-5` to `+15 dB` (negatives), 7-band EQ, tanh distortion, pitch shift (±3 semitones), band-stop filter, colored noise, gain (`-45` to `0 dB`).
- **Precomputed ambient negatives (`kahrendt/microwakeword`):** `speech`, `dinner_party`, `no_speech` (plus `dinner_party_eval` / DiPCo strictly for validation/testing).

## Evaluation

### 1. Streaming Quantized TFLite ROC (`testing` + `testing_ambient` DiPCo)

`sliding_window_length = 5`, `ignore_slices_after_accept = 25`, partial AUC (≤ 2 FA/hr) = `0.05310`:

| Cutoff | False Rejection Rate (FRR) | Recall | Ambient False Accepts / hr (FAPH) |
|---:|---:|---:|---:|
| **0.96** *(default)* | **0.0465** | **95.35%** | **0.000** |
| 0.95 | 0.0427 | 95.73% | 0.187 |
| 0.92 | 0.0346 | 96.54% | 0.375 |
| 0.91 | 0.0331 | 96.69% | 0.562 |
| 0.88 | 0.0285 | 97.15% | 0.750 |
| 0.86 | 0.0265 | 97.35% | 0.937 |
| 0.83 | 0.0235 | 97.65% | 1.125 |
| 0.77 | 0.0196 | 98.04% | 1.312 |
| 0.74 | 0.0173 | 98.27% | 1.500 |
| 0.71 | 0.0154 | 98.46% | 1.875 |

### 2. Unseen Out-of-Distribution Test (macOS `say`, never seen in training)

40 positive clips (`"Hey Skydive"` across 20 US/UK/AU/IE/IN voices × normal & fast speed) + 30 adversarial/casual negative sentences scored via `wakedive-cli` (verified bit-exact to upstream `pymicro-wakeword` to 4 decimal places):

- At default **`cutoff = 0.96`**: **39/40 recall (97.5%)**, **0/30 hard-negative false positives (0.0%)**
- Highest-scoring hard negative: `"Hey spider man"` (`0.9500`, rejected at `0.96`).
- `"Skydive is awesome"` (`0.0102`), `"Hey Siri open calendar"` (`0.0070`), `"Hey Claude check this"` (`0.0047`), `"Hey Codex run tests"` (`0.1063`), `"Hey guys welcome to ThursdAI"` (`0.0758`), `"Let us open skydive later"` (`0.3133`), `"Hey Skype call mom"` (`0.5492`).
- Single OOD miss: robotic Eloquence `Rocko (English (UK))` at normal speed (`0.4594`; same voice at fast speed hit `0.9852`).

## Performance & Parity

- **Apple M3 Max (1 thread, `libtensorflowlite_c`):** 300 s of audio (10,000 inferences) in `0.1612 s` (`RTF = 0.000537`, **0.054% of 1 core**, 1,861× real-time).
- **Live mic (`4096`-frame AUHAL, 48 kHz → 16 kHz FIR, continuous ungated):** `0.48%` CPU (of 1 core), `19.4 MB` RSS, `11.6 Hz` IOProc wakeups, `0` dropped samples.

## Limitations & License

- Trained entirely on synthetic positives; if a specific speaker's voice triggers inconsistently in a noisy room, lower the **Detection threshold** slider slightly in Wake Dive's menu bar popover (e.g. `0.88–0.92`) or re-train with a few real voice recordings mixed in.
- Because `kahrendt/microwakeword` negative spectrogram packs are licensed under **CC-BY-NC-4.0** (and augmentation mixes ESC-50 and FMA), these **trained weights (`hey_skydive.tflite`) are for non-commercial personal use only**. The Wake Dive application code and training scripts are Apache-2.0.
