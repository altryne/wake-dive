import Foundation

/// Lightweight adaptive RMS energy gate with hangover.
/// Computes RMS with integer multiply-accumulate (zero per-sample floating-point divide)
/// so the caller can skip the entire spectrogram frontend and neural network during silence,
/// then replay a short PCM pre-roll buffer when `didJustOpen` fires to warm PCAN cleanly.
public final class EnergyGate {
    public private(set) var noiseFloorDb: Float = -60.0
    public private(set) var lastRmsDb: Float = -90.0
    public private(set) var isOpen: Bool = true // start open briefly for warmup

    private var samplesUntilClose: Int = 16000
    private var didResetModelSinceClose: Bool = false

    public init() {}

    public func reset() {
        noiseFloorDb = -60.0
        lastRmsDb = -90.0
        isOpen = true
        samplesUntilClose = 16000
        didResetModelSinceClose = false
    }

    /// Evaluates a chunk of 16 kHz Int16 PCM samples.
    /// Returns `(runInference, didJustOpen, resetModel)`.
    public func evaluate(
        samples: UnsafeBufferPointer<Int16>,
        floorDb: Float,
        marginDb: Float,
        hangoverSeconds: Double
    ) -> (runInference: Bool, didJustOpen: Bool, resetModel: Bool) {
        let count = samples.count
        guard count > 0, let base = samples.baseAddress else {
            return (isOpen, false, false)
        }

        var sumSq: Int64 = 0
        for i in 0..<count {
            let v = Int64(base[i])
            sumSq &+= v &* v
        }
        let meanSq = Double(sumSq) / (Double(count) * 1_073_741_824.0) // 32768^2
        let rmsDb = Float(10.0 * log10(max(meanSq, 1e-12)))
        lastRmsDb = rmsDb

        // Asymmetric adaptive noise floor: follows drops quickly, drifts upward slowly
        // so steady room HVAC / fan noise doesn't pin the gate open forever.
        if rmsDb < noiseFloorDb {
            noiseFloorDb = noiseFloorDb * 0.85 + rmsDb * 0.15
        } else {
            let alpha: Float = isOpen ? 0.004 : 0.012
            noiseFloorDb = min(-25.0, noiseFloorDb * (1.0 - alpha) + rmsDb * alpha)
        }

        let threshold = max(floorDb, noiseFloorDb + marginDb)
        if rmsDb >= threshold {
            let justOpened = !isOpen
            isOpen = true
            didResetModelSinceClose = false
            samplesUntilClose = Int(max(0.5, hangoverSeconds) * 16000.0)
            return (true, justOpened, false)
        }

        if isOpen {
            samplesUntilClose -= count
            if samplesUntilClose <= 0 {
                isOpen = false
                if !didResetModelSinceClose {
                    didResetModelSinceClose = true
                    return (false, false, true)
                }
                return (false, false, false)
            }
            return (true, false, false)
        }

        return (false, false, false)
    }
}
