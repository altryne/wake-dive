# Wake Dive 0.5 engine benchmark

[Read the three-pass story](BLOOD.md) or [watch the animation](assets/blood-three-passes.gif).

## Current M4 Mac mini comparison

The original C++ reference uses NEON and Accelerate. The Blood port now calls the same Apple FFT on Mac. Windows uses the portable fixed-point Blood FFT. Both platforms use the same Blood code for the window, filterbank, noise estimation, gain, quantization, neural network and wake decision.

### Rebuilt from source with an identical timing loop

**The optimized Blood engine used 35.2% less time for 80 ms chunks and 35.6% less for one-second chunks.** These are median elapsed milliseconds for 3,000 seconds of audio. The script discarded the first pair, then alternated the two engines over five measured runs. Each full run completed 100,000 inferences. The frontend-only runs skipped the network.

| Chunk | Backend | Median ms | Five measured times in ms |
|---|---|---:|---|
| 80 ms | C++ full | 336.420 | 336.420, 377.452, 333.949, 353.763, 334.211 |
| 80 ms | Blood full | 217.886 | 217.886, 221.543, 215.162, 230.802, 215.549 |
| 80 ms | C++ frontend | 237.585 | 218.150, 218.901, 237.585, 248.254, 273.863 |
| 80 ms | Blood frontend | 156.424 | 152.109, 244.960, 151.677, 161.673, 156.424 |
| 1 s | C++ full | 332.136 | 332.136, 339.093, 331.919, 330.969, 566.448 |
| 1 s | Blood full | 213.819 | 215.181, 215.239, 213.819, 212.574, 213.532 |
| 1 s | C++ frontend | 217.059 | 216.977, 217.059, 217.646, 217.328, 216.479 |
| 1 s | Blood frontend | 150.690 | 150.535, 151.012, 150.405, 150.690, 153.733 |

A separate control gave C++ the same 32-byte FFT gap using a replacement FFT object and an independently built Swift wrapper. Full-engine medians with 80 ms chunks were 333.725 ms for C++ and 215.641 ms for Blood. With one-second chunks they were 332.552 ms and 216.265 ms respectively. The buffer layout change alone cannot account for the difference.

### Initial win

The Mac processed 3,000 seconds of repeated seeded audio in each trial, with 100,000 inferences per full run. The following are median elapsed milliseconds from five interleaved release runs. Lower is better.

| M4 build | 80 ms chunks | 1 s chunks |
|---|---:|---:|
| Original C++ NEON | 570.1 | 370.3 |
| Optimized Blood with adjacent FFT planes | 399.5 | 425.2 |
| Optimized Blood with 32-byte gap | 217.4 | 212.4 |

The final build won every full trial, including against the quickest C++ time. Baseline times varied substantially. Even comparing each side's fastest time, this build took about 36% less time. This is a comparison of two implementations on this M4. It cannot establish that one programming language is inherently faster.

The Swift adapter now owns the engine state and calls Blood synchronously. This removes a worker thread, two semaphore operations in each direction and the chunk copy. The shared engine specializes the pinned layer shapes, uses vector instructions for PCM conversion, windowing and inference, and folds the log and quantization operations into one exact table for the pinned model. Windows also computes four fixed-point FFT butterflies in parallel.

The Mac adapter uses Apple's real FFT. Profiling attributed 44% of the time in an intermediate audio frontend to the FFT. Leaving eight floats between the real and imaginary planes and converting each plane separately produced the fastest result here. Keeping both calls on the same Apple library makes the difference in layout especially relevant.

### Accuracy checks

All 5,620 synthetic chunk score comparisons against the original C++ engine matched at 480, 1,280 and 16,000 frames per call. These inputs mostly produced low scores. The FFT layout change affected 331 of 2,360,000 intermediate power bins. The maximum change in either rounded complex component was one integer unit. The score check does not establish bit-identical intermediate features or equal recall on genuine positive wake phrases. No live microphone or positive speech check was used for this benchmark.

## Windows x64 comparison

The same PC ran the previous Blood build and the optimized Blood build on 300 seconds of the CLI's repeated seeded PCM in 80 ms chunks. The time includes startup, file reading and model loading. Both binaries reported 9,999 inferences, a 0.0015625 peak mean score and no trigger. This test starts cold. The Mac benchmark warms up first.

| Build | Median of 9 runs in ms | Individual runs in ms |
|---|---:|---|
| Previous SIMD | 302.789 | 317.152, 298.835, 299.014, 300.337, 302.789, 303.342, 303.729, 298.650, 306.735 |
| Optimized | 128.137 | 130.656, 126.798, 128.137, 126.646, 125.733, 129.287, 129.009, 128.024, 131.726 |

The two binaries ran in alternating order after one discarded pair. Use `python scripts/compare_engines.py --windows OLD_CLI NEW_CLI --runs 9` with a copy of the pinned wake model beside each CLI. This measures the Windows port against its previous version. The original Apple-specific C++ engine has no Windows release.

## Earlier M4 results before removing the worker thread

Each time below is elapsed milliseconds for the same 300 seconds of seeded 16 kHz mono PCM. Lower is better. Each run completed 10,000 inferences. Five paired runs used the same wake model on the same Mac.

| Input per call | Backend | Five measurements in ms | Median in ms |
|---|---|---|---:|
| 80 ms | C++ NEON | 55.4, 58.0, 53.8, 58.5, 33.4 | 55.4 |
| 80 ms | Blood SIMD | 143.3, 142.1, 143.0, 143.0, 143.6 | 143.0 |
| 1 s | C++ NEON | 54.3, 33.4, 33.3, 33.2, 33.4 | 33.4 |
| 1 s | Blood SIMD | 126.0, 120.5, 120.5, 120.1, 120.1 | 120.5 |

The C++ times varied enough to warrant a longer check. Across three 3,000-second runs, Blood took **4.2 times** the C++ time at 80 ms and **3.5 times** at 1 s. The short-run ratios were 2.6 and 3.6. Core placement was uncontrolled.

### What changed

| Blood revision | 80 ms median | 1 s median |
|---|---:|---:|
| First port | 555.3 ms | 272.4 ms |
| Persistent engine across Swift calls | 274.0 ms | 251.4 ms |
| Persistent engine with SIMD and FFT changes | 143.0 ms | 120.5 ms |

Keeping model state alive saved the most time on small inputs. This earlier build used signed vector dot products for dense layers, parallel channel operations for depthwise layers, and streamlined fixed-point FFT and PCM processing. The linked arm64 inference function contained five `sdot.4s` instructions. The timing includes calls across the Swift bridge. Language, FFT implementation, vectorization and bridge overhead all differ, so the results cannot isolate a language effect.

## Repeating the Mac comparison

The reference is commit `5c958da339b18ba8f5006d51438b940b968a41b5`. The candidate used Blood 0.0.21 and Swift 6.4 on Apple Silicon, macOS 27.2 with SDK 26.5, targeting macOS 14. Use separate source directories for the two versions. Build the Blood library only for the candidate.

```sh
bash scripts/build_blood.sh   # candidate only
swift build -c release --product wakedive-cli
.build/release/wakedive-cli bench --seconds 300 --model Models/hey_skydive.json
```

The new CLI accepts `--chunk-frames 1280` for 80 ms callbacks and `--frontend-only` to exclude the network. The seeded 16,000-sample block repeats across callback boundaries with no timed input allocation. The CLI warms up on five seconds of audio. For a paired run in a Git clone with the reference commit available, run the following from the candidate root.

```sh
python3 scripts/compare_engines.py --seconds 3000 --runs 5
```

The script copies the reference sources to a temporary directory, gives its CLI the same timing loop, and checks backend names and inference counts. Both executables use the same manifest and the same pseudo-random inputs. No microphone or application launch is involved. The script alternates trial order to limit bias. Core placement is uncontrolled.

The Mac measurements cover the wake engine only. They exclude the live microphone, speaker model, Apple speech recognition, network, UI, and Skydive launch. They cannot predict Windows performance, CPU residency, battery drain, or how fast Skydive opens.

## Offline checks

- The optimized Mac build passed 16 shared Blood tests, 123 Swift assertions in a standalone harness and AddressSanitizer. Full XCTest was unavailable on the Command Line Tools host.
- Windows passed 26 Blood tests, a hidden native tray and UDP loopback check, and a 512-component CAM++ inference check. The shared reference tests cover frontend bytes and scores.
- Windows speaker checks used the first two seconds of [3D-Speaker sample files](https://github.com/csukuangfj/sr-data/tree/main/test/3d-speaker), converted to mono 16 kHz PCM16. See the [sherpa-onnx test procedure](https://github.com/k2-fsa/sherpa/blob/master/docs/source/onnx/javascript-api/examples/speaker_identification.rst). With the same language suffix, speaker1_a versus speaker1_b scored 0.5593 (en) and 0.3923 (cn). Against speaker2_a the scores were 0.0149 and 0.0363. The default cutoff is 0.34. Comparisons across language suffixes also scored low. The filenames alone do not establish cross-language identity.
- This small sample cannot establish a false-accept rate or verify the owner's voice. Live enrollment and simultaneous PC and Mac activation remain untested.
