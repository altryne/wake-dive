import CMicroFrontend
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
    case missingDylib(String)
    case missingModel(String)
    case initFailed(String)

    public var errorDescription: String? {
        switch self {
        case .manifestLoadFailed(let s): return "Failed to load model manifest: \(s)"
        case .missingDylib(let s): return "Missing libtensorflowlite_c.dylib: \(s)"
        case .missingModel(let s): return "Missing wake word model: \(s)"
        case .initFailed(let s): return "Failed to initialize microWakeWord: \(s)"
        }
    }
}

public final class MicroWakeWordEngine {
    public let manifest: MicroWakeWordManifest
    public let modelURL: URL
    public let info: WDMicroWakeWordInfo

    private var handle: OpaquePointer?
    private var window: [Float]
    private var windowIndex: Int = 0
    private var windowCount: Int = 0
    private var probScratch: [Float]

    public var slidingWindowSize: Int { manifest.micro.slidingWindowSize }
    public var defaultCutoff: Float { manifest.micro.probabilityCutoff }
    public var usingNativeNEON: Bool { info.using_native_neon != 0 }
    public var backendName: String { usingNativeNEON ? "neon-mixednet" : "tflite" }

    public init(manifestURL: URL, dylibURL: URL?, numThreads: Int32 = 1) throws {
        if let dylibURL, !FileManager.default.fileExists(atPath: dylibURL.path) {
            throw MicroWakeWordError.missingDylib(dylibURL.path)
        }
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

        var errBuf = [CChar](repeating: 0, count: 512)
        guard let ctx = wd_mww_create(dylibURL?.path, modelURL.path, numThreads, &errBuf, errBuf.count) else {
            let msg = String(cString: errBuf)
            throw MicroWakeWordError.initFailed(msg)
        }
        self.handle = ctx

        var info = WDMicroWakeWordInfo()
        wd_mww_get_info(ctx, &info)
        self.info = info

        let winSize = max(1, manifest.micro.slidingWindowSize)
        self.window = [Float](repeating: 0, count: winSize)
        self.probScratch = [Float](repeating: 0, count: 256)
    }

    deinit {
        if let ctx = handle {
            wd_mww_destroy(ctx)
            handle = nil
        }
    }

    public func reset(keepFrontendWarm: Bool = false) {
        clearWindow()
        guard let ctx = handle else { return }
        if keepFrontendWarm {
            _ = wd_mww_reset_model(ctx)
        } else {
            _ = wd_mww_reset(ctx)
        }
    }

    private func clearWindow() {
        for i in 0..<window.count { window[i] = 0 }
        windowIndex = 0
        windowCount = 0
    }

    /// Processes 16 kHz mono signed 16-bit PCM samples.
    /// Must be called from a single serial queue (not thread-safe).
    public func process(
        samples: UnsafeBufferPointer<Int16>,
        cutoff: Float? = nil,
        runInference: Bool = true
    ) -> EngineProcessResult {
        guard let ctx = handle, let base = samples.baseAddress, samples.count > 0 else {
            return EngineProcessResult(
                maxMeanProbability: 0,
                lastMeanProbability: 0,
                lastRawProbability: 0,
                triggered: false,
                inferencesRun: 0
            )
        }

        let needed = max(64, samples.count / 160 + 4)
        if probScratch.count < needed {
            probScratch = [Float](repeating: 0, count: needed)
        }

        let count = probScratch.withUnsafeMutableBufferPointer { buf -> Int32 in
            wd_mww_process_pcm16(
                ctx,
                base,
                samples.count,
                runInference ? 1 : 0,
                buf.baseAddress,
                Int32(buf.count)
            )
        }

        let threshold = cutoff ?? defaultCutoff
        let n = Int(min(Int32(probScratch.count), max(0, count)))
        var maxMean: Float = 0
        var lastMean: Float = 0
        var lastRaw: Float = 0
        var triggered = false

        let winCap = window.count
        for i in 0..<n {
            let p = probScratch[i]
            lastRaw = p
            if windowCount < winCap {
                windowCount += 1
            }
            window[windowIndex] = p
            windowIndex = (windowIndex + 1) % winCap

            if windowCount == winCap {
                var sum: Float = 0
                for j in 0..<winCap { sum += window[j] }
                let mean = max(0, sum / Float(winCap))
                lastMean = mean
                if mean > maxMean { maxMean = mean }
                if mean > threshold { triggered = true }
            }
        }

        return EngineProcessResult(
            maxMeanProbability: maxMean,
            lastMeanProbability: lastMean,
            lastRawProbability: lastRaw,
            triggered: triggered,
            inferencesRun: n
        )
    }

    public static func resolveDefaultDylibURL(bundle: Bundle = .main) -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let fw = bundle.privateFrameworksURL {
            candidates.append(fw.appendingPathComponent("libtensorflowlite_c.dylib"))
        }
        if let exec = bundle.executableURL?.deletingLastPathComponent() {
            candidates.append(exec.appendingPathComponent("../Frameworks/libtensorflowlite_c.dylib").standardizedFileURL)
            candidates.append(exec.appendingPathComponent("libtensorflowlite_c.dylib"))
        }
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent("Vendor/lib/libtensorflowlite_c.dylib"))
        return candidates.first { fm.fileExists(atPath: $0.path) }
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
