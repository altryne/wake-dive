# Wake Dive 0.5, rewritten in Blood

We wanted to say **"Hey Skydive"** at either computer and have the right one answer. That meant getting a Mac menu bar app onto Windows, keeping Voice Match, and making both devices agree on who should wake up.

We moved the wake engine into [Blood](https://github.com/anomalyco/blood). The first time we ran it on the M4 Mac mini, five minutes of audio took **555 milliseconds**. Our C++ reference could do it in about 34 milliseconds. It took us three tries to beat it.

![Wake Dive processing time fell across three changes. The rebuilt Blood engine processed 50 minutes in 218 milliseconds versus 336 for C++.](assets/blood-three-passes.gif)

## 1. Stop rebuilding the model

Every 80 milliseconds, the Mac handed us another chunk of audio. We were paying to set up the model every time. Keeping the engine alive between calls cut the five-minute run from **555.3 to 274.0 ms**. It still lost to C++.

## 2. Do more work per instruction

We packed signed 8-bit weights into vectors and used SIMD dot products. That let the chip multiply several pairs of numbers in one instruction. We also ran filters across multiple channels together. The same five minutes now took **143.0 ms**.

We split the benchmark into audio processing and inference. That showed where to look next. Most of the remaining time went into preparing the audio before it reached the neural network.

## 3. Change how the audio reaches the model

The Mac now calls Blood directly. We removed a thread switch and a buffer copy, processed microphone samples in parallel, and reused Apple's accelerated FFT. Then we found a surprisingly effective change on the M4. Leaving **32 bytes** between two FFT buffers made the transform run faster.

We gave C++ the same gap as a control. Blood still won.

## Did it hold up on a longer run?

We rebuilt both engines and ran them in alternating order. Each processed the same 50 minutes of synthetic audio in 80 ms chunks, completing 100,000 inferences. Median elapsed time across five runs was **217.886 ms for Blood** and **336.420 ms for C++**. That saves 35.2% of processing time on this M4.

The first three builds ran on five minutes of audio. We divided each time by the length of its input so the animation and table use the same scale throughout.

| Version | Elapsed ms per minute of input | Input length |
|---|---:|---:|
| First Blood port | 111.06 | 5 min |
| 1. Reuse model state | 54.80 | 5 min |
| 2. Vectorize inference | 28.60 | 5 min |
| 3. Optimize audio processing | 4.36 | 50 min |
| Original C++ in the final comparison | 6.73 | 50 min |

On Windows x64, the new Blood build also took **58% less time** than the previous Blood build in a separate test including startup and file reading. The original Mac C++ engine depended on Apple libraries, so we used the previous Windows build as the baseline.

The Mac engines agreed on all 5,620 synthetic score comparisons. Those scores were mostly near zero. Real-world wake accuracy and battery life need separate tests. [Raw timings, caveats and reproduction steps](BENCHMARK.md) are available.

## What you get

The Mac menu bar and Windows tray now use the same wake model, speaker features, similarity scoring and device selection. Train Voice Match on each computer. Turn on LAN coordination on both to let recent mouse and keyboard activity help choose which one answers. Voice profiles stay on each device.

[Mac setup](README.md#try-wake-dive-05) / [Windows setup](windows/README.md) / [Shared engine](shared/)

*The animation uses the [Blood wordmark](https://github.com/anomalyco/blood) and two original images generated for this update.*
