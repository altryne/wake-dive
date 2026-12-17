import Foundation

/// Lightweight adaptive RMS energy gate with hangover.
/// Keeps the microfrontend PCAN noise reduction warm at all times, while allowing
/// the caller to skip TFLite neural-network invocations during sustained silence.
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
    /// Returns `(shouldRunInference, shouldResetModelNow)`.
    public func evaluate(
        samples: UnsafeBufferPointer<Int16>,
        floorDb: Float,
        marginDb: Float,
        hangoverSeconds: Double
    ) -> (runInference: Bool, resetModel: Bool) {
        let count = samples.count
        guard count > 0, let base = samples.baseAddress else {
            return (isOpen, false)
        }

        var sumSq: Double = 0
        for i in 0..<count {
            let v = Double(base[i]) / 32768.0
            sumSq += v * v
        }
        let rms = sqrt(sumSq / Double(count))
        let rmsDb = Float(20.0 * log10(max(rms, 1e-6)))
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
            isOpen = true
            didResetModelSinceClose = false
            samplesUntilClose = Int(max(0.5, hangoverSeconds) * 16000.0)
            return (true, false)
        }

        if isOpen {
            samplesUntilClose -= count
            if samplesUntilClose <= 0 {
                isOpen = false
                if !didResetModelSinceClose {
                    didResetModelSinceClose = true
                    return (false, true)
                }
                return (false, false)
            }
            return (true, false)
        }

        return (false, false)
    }
}
