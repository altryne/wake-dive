import Accelerate
import Foundation

/// Exact 80-bin Kaldi log-mel filterbank extractor (`16 kHz`, `25 ms` Povey window, `10 ms` hop,
/// `preemph = 0.97`, DC removal, `snip_edges = false`, `20..8000 Hz`, per-utterance CMN)
/// accelerated with Apple `vDSP`. Matches `kaldi-native-fbank` defaults used by 3D-Speaker CAM++.
public enum KaldiFbank {
    public static let sampleRate: Int = 16_000
    public static let frameLength: Int = 400 // 25 ms
    public static let frameShift: Int = 160  // 10 ms
    public static let fftSize: Int = 512
    public static let log2n: vDSP_Length = 9
    public static let numFftBins: Int = 256  // 0..<fftSize/2 (excludes Nyquist, matching Kaldi)
    public static let numBins: Int = 80
    public static let preemph: Float = 0.97
    public static let lowFreq: Float = 20.0
    public static let highFreq: Float = 8_000.0

    private struct MelBin {
        let firstK: Int
        let weights: [Float]
    }

    private final class Tables {
        let window: [Float]
        let melBins: [MelBin]
        let fftSetup: FFTSetup

        init() {
            var win = [Float](repeating: 0, count: KaldiFbank.frameLength)
            let a = (2.0 * Float.pi) / Float(KaldiFbank.frameLength - 1)
            for i in 0..<KaldiFbank.frameLength {
                let hann = 0.5 - 0.5 * cosf(a * Float(i))
                win[i] = powf(max(0, hann), 0.85) // Povey window
            }
            self.window = win

            @inline(__always)
            func melScale(_ freq: Float) -> Float {
                1127.0 * logf(1.0 + freq / 700.0)
            }

            let melLow = melScale(KaldiFbank.lowFreq)
            let melHigh = melScale(KaldiFbank.highFreq)
            let melDelta = (melHigh - melLow) / Float(KaldiFbank.numBins + 1)
            let binWidth = Float(KaldiFbank.sampleRate) / Float(KaldiFbank.fftSize)

            var bins: [MelBin] = []
            bins.reserveCapacity(KaldiFbank.numBins)
            for b in 0..<KaldiFbank.numBins {
                let left = melLow + Float(b) * melDelta
                let center = melLow + Float(b + 1) * melDelta
                let right = melLow + Float(b + 2) * melDelta
                var firstK = -1
                var w: [Float] = []
                for k in 0..<KaldiFbank.numFftBins {
                    let m = melScale(Float(k) * binWidth)
                    if m > left && m < right {
                        let val = (m <= center)
                            ? (m - left) / (center - left)
                            : (right - m) / (right - center)
                        if firstK < 0 { firstK = k }
                        w.append(val)
                    } else if firstK >= 0 {
                        break
                    }
                }
                bins.append(MelBin(firstK: max(0, firstK), weights: w))
            }
            self.melBins = bins
            self.fftSetup = vDSP_create_fftsetup(KaldiFbank.log2n, FFTRadix(kFFTRadix2))!
        }

        deinit {
            vDSP_destroy_fftsetup(fftSetup)
        }
    }

    private static let tables = Tables()

    /// Computes `[numFrames, 80]` row-major float32 features from 16 kHz mono Int16 PCM
    /// (normalized to `[-1, 1]`, matching `3dspeaker_speech_campplus_sv_en_voxceleb_16k`).
    /// Returns `(features, numFrames)`. Empty if input is too short (`< 160` samples).
    public static func extract(
        pcm16: UnsafeBufferPointer<Int16>,
        applyCMN: Bool = true
    ) -> (data: [Float], frames: Int) {
        let n = pcm16.count
        guard n >= frameShift, let src = pcm16.baseAddress else { return ([], 0) }
        let numFrames = (n + frameShift / 2) / frameShift
        guard numFrames > 0 else { return ([], 0) }

        let tbl = tables
        let halfN = fftSize / 2
        let scale: Float = 1.0 / 32768.0
        let eps: Float = Float.ulpOfOne // FLT_EPSILON (1.1920929e-7)

        var frame = [Float](repeating: 0, count: frameLength)
        var real = [Float](repeating: 0, count: halfN)
        var imag = [Float](repeating: 0, count: halfN)
        var power = [Float](repeating: 0, count: numFftBins)
        var out = [Float](repeating: 0, count: numFrames * numBins)
        var colSum = [Double](repeating: 0, count: numBins)

        real.withUnsafeMutableBufferPointer { rBuf in
            imag.withUnsafeMutableBufferPointer { iBuf in
                var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                let halfShift = frameShift / 2
                let halfLen = frameLength / 2

                for f in 0..<numFrames {
                    let start = f * frameShift + halfShift - halfLen
                    if start >= 0 && start + frameLength <= n {
                        for i in 0..<frameLength {
                            frame[i] = Float(src[start + i]) * scale
                        }
                    } else {
                        for i in 0..<frameLength {
                            var idx = start + i
                            while idx < 0 || idx >= n {
                                if idx < 0 {
                                    idx = -idx - 1
                                } else {
                                    idx = 2 * n - 1 - idx
                                }
                            }
                            frame[i] = Float(src[idx]) * scale
                        }
                    }

                    // Remove per-frame DC offset
                    var mean: Float = 0
                    vDSP_meanv(frame, 1, &mean, vDSP_Length(frameLength))
                    var negMean = -mean
                    vDSP_vsadd(frame, 1, &negMean, &frame, 1, vDSP_Length(frameLength))

                    // Pre-emphasis (in-place backward pass; Kaldi scales sample 0 by 1 - preemph)
                    for i in stride(from: frameLength - 1, through: 1, by: -1) {
                        frame[i] -= preemph * frame[i - 1]
                    }
                    frame[0] *= (1.0 - preemph)

                    // Apply Povey window
                    vDSP_vmul(frame, 1, tbl.window, 1, &frame, 1, vDSP_Length(frameLength))

                    // Pack real [0..<400] into split complex (zero-padded to 512)
                    let packed = frameLength / 2 // 200
                    for i in 0..<packed {
                        rBuf[i] = frame[2 * i]
                        iBuf[i] = frame[2 * i + 1]
                    }
                    for i in packed..<halfN {
                        rBuf[i] = 0
                        iBuf[i] = 0
                    }

                    vDSP_fft_zrip(tbl.fftSetup, &split, 1, log2n, FFTDirection(FFT_FORWARD))

                    // vDSP_fft_zrip scales forward output by 2x; divide power by 4.
                    // DC is packed in realp[0] (imagp[0] holds Nyquist, excluded from numFftBins).
                    let dc = rBuf[0] * 0.5
                    power[0] = dc * dc
                    for k in 1..<numFftBins {
                        let re = rBuf[k] * 0.5
                        let im = iBuf[k] * 0.5
                        power[k] = re * re + im * im
                    }

                    let rowOffset = f * numBins
                    for b in 0..<numBins {
                        let mb = tbl.melBins[b]
                        var energy: Float = 0
                        let fk = mb.firstK
                        let ws = mb.weights
                        for j in 0..<ws.count {
                            energy += power[fk + j] * ws[j]
                        }
                        let val = logf(max(energy, eps))
                        out[rowOffset + b] = val
                        if applyCMN {
                            colSum[b] += Double(val)
                        }
                    }
                }
            }
        }

        if applyCMN {
            let invT = 1.0 / Double(numFrames)
            var colMean = [Float](repeating: 0, count: numBins)
            for b in 0..<numBins {
                colMean[b] = Float(colSum[b] * invT)
            }
            for f in 0..<numFrames {
                let rowOffset = f * numBins
                for b in 0..<numBins {
                    out[rowOffset + b] -= colMean[b]
                }
            }
        }

        return (out, numFrames)
    }

    public static func extract(pcm16: [Int16], applyCMN: Bool = true) -> (data: [Float], frames: Int) {
        pcm16.withUnsafeBufferPointer { extract(pcm16: $0, applyCMN: applyCMN) }
    }
}
