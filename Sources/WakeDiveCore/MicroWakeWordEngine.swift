import Accelerate
import BloodWake
import Foundation

public struct MicroWakeWordManifest: Codable {
    public struct MicroConfig: Codable {
        public let probabilityCutoff: Float
        public let featureStepSize: Int
        public let slidingWindowSize: Int
        public let tensorArenaSize: Int?

        enum CodingKeys: String, CodingKey {
            case probabilityCutoff = "probability_cutoff"
            case featureStepSize = "feature_step_size"
            case slidingWindowSize = "sliding_window_size"
            case tensorArenaSize = "tensor_arena_size"
        }
    }

    public let type: String
    public let wakeWord: String
    public let author: String?
    public let model: String
    public let version: Int?
    public let micro: MicroConfig

    enum CodingKeys: String, CodingKey {
        case type
        case wakeWord = "wake_word"
        case author
        case model
        case version
        case micro
    }
}

public struct EngineProcessResult {
    public let maxMeanProbability: Float
    public let lastMeanProbability: Float
    public let lastRawProbability: Float
    public let triggered: Bool
    public let inferencesRun: Int
}

public enum MicroWakeWordError: Error, LocalizedError {
    case manifestLoadFailed(String)
    case missingModel(String)
    case initFailed(String)

    public var errorDescription: String? {
        switch self {
        case .manifestLoadFailed(let s): return "Failed to load model manifest: \(s)"
        case .missingModel(let s): return "Missing wake word model: \(s)"
        case .initFailed(let s): return "Failed to initialize microWakeWord: \(s)"
        }
    }
}

// All storage is owned by the engine and used only on its serial queue.
// The FFT callback borrows the window and writes its power spectrum inline.
private final class AppleSpectrum {
    typealias Compute = @convention(c) (UInt64, UnsafePointer<Int32>, Int32, UnsafeMutablePointer<Int64>) -> Void
    let setup: FFTSetup
    let time = UnsafeMutablePointer<Float>.allocate(capacity: 512)
    // A 32-byte gap between 256-float planes substantially reduces the
    // time spent inside vDSP_fft_zrip on M4. Keep the gap out of conversion.
    let split = UnsafeMutablePointer<Float>.allocate(capacity: 520)
    let bins = UnsafeMutablePointer<Int32>.allocate(capacity: 512)

    init(setup: FFTSetup) { self.setup = setup }

    deinit {
        vDSP_destroy_fftsetup(setup)
        time.deallocate()
        split.deallocate()
        bins.deallocate()
    }

    static let compute: Compute = { context, samples, shift, power in
        let fft = Unmanaged<AppleSpectrum>.fromOpaque(UnsafeRawPointer(bitPattern: UInt(context))!).takeUnretainedValue()
        let work = fft.split
        var parts = DSPSplitComplex(realp: work, imagp: work + 264)
        vDSP_vflt32(samples, 1, fft.time, 1, 512)
        fft.time.withMemoryRebound(to: DSPComplex.self, capacity: 256) {
            vDSP_ctoz($0, 2, &parts, 1, 256)
        }
        vDSP_fft_zrip(fft.setup, &parts, 1, 9, FFTDirection(FFT_FORWARD))
        // Real FFT returns twice the DFT. Scale by 2^shift / (2 * 512).
        var scale = Float(1 << Int(shift)) / 1024
        vDSP_vsmul(work, 1, &scale, work, 1, 256)
        vDSP_vsmul(parts.imagp, 1, &scale, parts.imagp, 1, 256)
        let bins = fft.bins
        vDSP_vfixr32(work, 1, bins, 1, 256)
        vDSP_vfixr32(parts.imagp, 1, bins + 256, 1, 256)
        for k in 5...240 {
            let r = bins[k], i = bins[k + 256]
            power[k] = Int64((r &* r) &+ (i &* i))
        }
    }
}

public final class MicroWakeWordEngine {
    public let manifest: MicroWakeWordManifest
    public let modelURL: URL
    public let backendName = "blood-mixednet"
    public let stride = 3
    public var slidingWindowSize: Int { manifest.micro.slidingWindowSize }
    public var defaultCutoff: Float { manifest.micro.probabilityCutoff }

    private let state: UnsafeMutablePointer<wake_Engine>
    private let spectrum: AppleSpectrum?
    private var io = [Float](repeating: 0, count: 5)
    private var pendingReset: UInt32 = 0

    public init(manifestURL: URL) throws {
        let data: Data
        do {
            data = try Data(contentsOf: manifestURL)
        } catch {
            throw MicroWakeWordError.manifestLoadFailed(error.localizedDescription)
        }
        do {
            self.manifest = try JSONDecoder().decode(MicroWakeWordManifest.self, from: data)
        } catch {
            throw MicroWakeWordError.manifestLoadFailed(error.localizedDescription)
        }
        let modelURL = manifestURL.deletingLastPathComponent().appendingPathComponent(manifest.model)
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw MicroWakeWordError.missingModel(modelURL.path)
        }
        self.modelURL = modelURL

        let bytes = [UInt8](try Data(contentsOf: modelURL))
        guard manifest.micro.slidingWindowSize == 5,
              manifest.micro.featureStepSize == 10 else {
            throw MicroWakeWordError.initFailed("Blood requires the published Hey Skydive weights and 10 ms / 5-score configuration.")
        }
        let storage = UnsafeMutablePointer<wake_Engine>.allocate(capacity: 1)
        memset(storage, 0, MemoryLayout<wake_Engine>.stride)
        guard wd_init(storage, bytes, bytes.count) == 1 else {
            storage.deallocate()
            throw MicroWakeWordError.initFailed("Unsupported or damaged Hey Skydive weights.")
        }
        state = storage
        spectrum = vDSP_create_fftsetup(9, FFTRadix(kFFTRadix2)).map { AppleSpectrum(setup: $0) }
    }

    deinit { state.deallocate() }

    public func reset(keepFrontendWarm: Bool = false) {
        pendingReset = max(pendingReset, keepFrontendWarm ? 2 : 4)
    }

    /// Must be called on a single serial queue.
    public func process(samples: UnsafeBufferPointer<Int16>, cutoff: Float? = nil,
                        runInference: Bool = true) -> EngineProcessResult {
        let bytes = UnsafeRawBufferPointer(samples)
        let flags = pendingReset | (runInference ? 1 : 0)
        let context = spectrum.map { UInt64(UInt(bitPattern: Unmanaged.passUnretained($0).toOpaque())) } ?? 0
        let callback = context == 0 ? 0 : unsafeBitCast(AppleSpectrum.compute, to: UInt64.self)
        guard !bytes.isEmpty, wd_process(state, bytes.baseAddress?.assumingMemoryBound(to: UInt8.self), bytes.count,
              cutoff ?? defaultCutoff, flags, callback, context, &io, 5) == 1 else {
            if !bytes.isEmpty { pendingReset = 4 }
            return EngineProcessResult(maxMeanProbability: 0, lastMeanProbability: 0,
                lastRawProbability: 0, triggered: false, inferencesRun: 0)
        }
        pendingReset = 0
        return EngineProcessResult(maxMeanProbability: io[0], lastMeanProbability: io[1],
            lastRawProbability: io[2], triggered: io[4] == 1, inferencesRun: Int(io[3]))
    }

    public static func resolveDefaultManifestURL(customPath: String? = nil, bundle: Bundle = .main) -> URL? {
        let fm = FileManager.default
        if let customPath, !customPath.isEmpty {
            let url = URL(fileURLWithPath: (customPath as NSString).expandingTildeInPath)
            if fm.fileExists(atPath: url.path) { return url }
        }
        var candidates: [URL] = []
        if let res = bundle.resourceURL {
            candidates.append(res.appendingPathComponent("Models/hey_skydive.json"))
            candidates.append(res.appendingPathComponent("hey_skydive.json"))
        }
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent("Models/hey_skydive.json"))
        return candidates.first { fm.fileExists(atPath: $0.path) }
    }
}
