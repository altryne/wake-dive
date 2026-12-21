import CoreML
import CryptoKit
import Foundation

public struct VoiceSample: Codable, Equatable, Identifiable, Sendable {
    public let id: String
    public let createdAt: Date
    public let deviceName: String
    public let durationSeconds: Double
    public let rmsDb: Float
    public let embedding: [Float]

    public init(
        id: String = UUID().uuidString,
        createdAt: Date = Date(),
        deviceName: String,
        durationSeconds: Double,
        rmsDb: Float,
        embedding: [Float]
    ) {
        self.id = id
        self.createdAt = createdAt
        self.deviceName = deviceName
        self.durationSeconds = durationSeconds
        self.rmsDb = rmsDb
        self.embedding = embedding
    }
}

public struct Voiceprint: Codable, Equatable, Sendable {
    public static let currentVersion = 1

    public var version: Int
    public var modelID: String
    public var samples: [VoiceSample]

    public init(
        version: Int = Voiceprint.currentVersion,
        modelID: String = SpeakerVerifier.modelID,
        samples: [VoiceSample] = []
    ) {
        self.version = version
        self.modelID = modelID
        self.samples = samples
    }

    public var isEmpty: Bool { samples.isEmpty }
    public var count: Int { samples.count }

    public static func l2Normalize(_ v: [Float]) -> [Float] {
        var sumSq: Double = 0
        for x in v { sumSq += Double(x) * Double(x) }
        guard sumSq > 1e-24 else { return v }
        let inv = Float(1.0 / sqrt(sumSq))
        return v.map { $0 * inv }
    }

    public static func cosineSimilarity(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Double = 0
        var na: Double = 0
        var nb: Double = 0
        for i in 0..<a.count {
            let x = Double(a[i])
            let y = Double(b[i])
            dot += x * y
            na += x * x
            nb += y * y
        }
        guard na > 1e-24, nb > 1e-24 else { return 0 }
        return Float(dot / sqrt(na * nb))
    }

    public func centroid(matchingDevice deviceName: String? = nil) -> [Float]? {
        let filtered = deviceName.map { dev in samples.filter { $0.deviceName == dev } } ?? samples
        guard let first = filtered.first, !first.embedding.isEmpty else { return nil }
        let dim = first.embedding.count
        var acc = [Double](repeating: 0, count: dim)
        var used = 0
        for s in filtered where s.embedding.count == dim {
            let u = Self.l2Normalize(s.embedding)
            for i in 0..<dim { acc[i] += Double(u[i]) }
            used += 1
        }
        guard used > 0 else { return nil }
        return Self.l2Normalize(acc.map { Float($0) })
    }

    /// Scores a probe embedding against the enrolled voiceprint.
    /// Uses the L2-normalized centroid (best separation on single-mic setups). If the user has
    /// enrolled at least 3 samples on `preferredDevice` alongside other microphones, takes the
    /// max of the overall centroid and that device's centroid so cross-mic FR shifts don't blur it.
    public func similarity(
        to probe: [Float],
        preferredDevice: String? = nil
    ) -> (score: Float, centroidScore: Float, maxSampleScore: Float) {
        guard !samples.isEmpty, let overall = centroid() else {
            return (0, 0, 0)
        }
        let uProbe = Self.l2Normalize(probe)
        let overallSim = Self.cosineSimilarity(uProbe, overall)
        var bestSample: Float = -1
        for s in samples where s.embedding.count == uProbe.count {
            let sim = Self.cosineSimilarity(uProbe, s.embedding)
            if sim > bestSample { bestSample = sim }
        }
        var score = overallSim
        if let dev = preferredDevice, !dev.isEmpty {
            let devCount = samples.reduce(0) { $0 + ($1.deviceName == dev ? 1 : 0) }
            if devCount >= 3 && devCount < samples.count, let devCent = centroid(matchingDevice: dev) {
                score = max(score, Self.cosineSimilarity(uProbe, devCent))
            }
        }
        return (score, overallSim, max(-1, bestSample))
    }
}

public enum SpeakerVerificationResult: Equatable, Sendable {
    case accepted(score: Float, threshold: Float, durationMs: Int)
    case rejected(score: Float, threshold: Float, durationMs: Int)
    case tooShort(voicedMs: Int)
    case notEnrolled
    case modelNotInstalled
    case failed(String)
}

public struct SpeakerEnrollmentOutcome: Equatable, Sendable {
    public let sample: VoiceSample
    public let totalCount: Int
    public let consistencyWithExisting: Float?
    public let voicedSeconds: Double
}

public enum SpeakerVerifierError: Error, LocalizedError {
    case modelNotInstalled
    case speechTooShort(voicedMs: Int)
    case speechTooQuiet
    case downloadFailed(String)
    case checksumMismatch(expected: String, actual: String)
    case archiveInvalid(String)
    case inferenceFailed(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotInstalled:
            return "Voice Match model is not installed yet."
        case .speechTooShort(let ms):
            return "Clip too short (\(ms) ms). Say \"Hey Skydive\" clearly."
        case .speechTooQuiet:
            return "Too quiet. Speak a little louder or closer to the mic."
        case .downloadFailed(let msg):
            return "Download failed: \(msg)"
        case .checksumMismatch:
            return "Downloaded model failed SHA-256 verification."
        case .archiveInvalid(let msg):
            return "Model archive invalid: \(msg)"
        case .inferenceFailed(let msg):
            return "Speaker inference failed: \(msg)"
        }
    }
}

/// Zero-idle-CPU on-device speaker verifier powered by 3D-Speaker CAM++ (Apache-2.0) on Core ML.
/// Never loads `MLModel` until verification or enrollment is invoked, so idle CPU is 0% and
/// idle extra memory is 0 MB.
public final class SpeakerVerifier: @unchecked Sendable {
    public static let modelID = "3dspeaker-campplus-voxceleb-int8-v1"
    public static let modelFilename = "speaker_id_campplus_int8.mlpackage.zip"
    public static let modelDownloadURL = URL(
        string: "https://github.com/altryne/wake-dive/releases/download/models-v1/speaker_id_campplus_int8.mlpackage.zip"
    )!
    public static let modelZipSHA256 = "7aa73b2e6a58217ff6438975425469c053b4547c7a0a2fec4067a42352015acd"
    public static let modelZipBytes: Int64 = 6_873_441

    public static let embeddingDim = 512
    public static let minVoicedSamples = 4_800   // 0.30 s
    public static let maxInputSamples = 32_000   // 2.00 s (single-segment CAM++ range)
    public static let minModelFrames = 24
    public static let maxModelFrames = 200
    public static let defaultThreshold: Float = 0.34
    public static let recommendedSampleCount = 5
    public static let maxSampleCount = 15

    public static let appSupportDirectory: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support", isDirectory: true)
        return base.appendingPathComponent("WakeDive", isDirectory: true)
    }()

    public static var defaultCompiledModelURL: URL {
        appSupportDirectory
            .appendingPathComponent("Models", isDirectory: true)
            .appendingPathComponent("speaker_id.mlmodelc", isDirectory: true)
    }

    public static var defaultVoiceprintURL: URL {
        appSupportDirectory.appendingPathComponent("voiceprint.json", isDirectory: false)
    }

    private let queue = DispatchQueue(label: "com.altryne.wakedive.speaker-verifier", qos: .userInitiated)
    private let stateLock = NSLock()
    private let voiceprintURL: URL
    private let customModelURL: URL?
    private var cachedModel: MLModel?
    private var cachedModelPath: String?
    private var _voiceprint: Voiceprint

    public init(
        voiceprintURL: URL = SpeakerVerifier.defaultVoiceprintURL,
        modelURL: URL? = nil
    ) {
        self.voiceprintURL = voiceprintURL
        self.customModelURL = modelURL
        self._voiceprint = Self.loadVoiceprintFromDisk(url: voiceprintURL)
    }

    public var voiceprint: Voiceprint {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _voiceprint
    }

    public var sampleCount: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _voiceprint.samples.count
    }

    public var isEnrolled: Bool { sampleCount > 0 }

    public var isModelInstalled: Bool {
        resolveModelURL() != nil
    }

    public func resolveModelURL() -> URL? {
        if let customModelURL, FileManager.default.fileExists(atPath: customModelURL.path) {
            return customModelURL
        }
        return Self.resolveDefaultModelURL()
    }

    public static func resolveDefaultModelURL() -> URL? {
        let fm = FileManager.default
        if let env = ProcessInfo.processInfo.environment["WAKEDIVE_SPEAKER_MODEL"], !env.isEmpty {
            let u = URL(fileURLWithPath: env)
            if fm.fileExists(atPath: u.path) { return u }
        }
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("Models/speaker_id.mlmodelc"))
            candidates.append(res.appendingPathComponent("Models/speaker_id.mlpackage"))
        }
        candidates.append(defaultCompiledModelURL)
        candidates.append(
            appSupportDirectory
                .appendingPathComponent("Models", isDirectory: true)
                .appendingPathComponent("speaker_id.mlpackage", isDirectory: true)
        )
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        candidates.append(cwd.appendingPathComponent("Models/speaker_id.mlmodelc"))
        candidates.append(cwd.appendingPathComponent("Models/speaker_id.mlpackage"))
        return candidates.first(where: { fm.fileExists(atPath: $0.path) })
    }

    public func unloadModel() {
        queue.async { [weak self] in
            self?.cachedModel = nil
            self?.cachedModelPath = nil
        }
    }

    /// Trims leading and trailing low-energy frames using 20 ms RMS windows, keeping a short
    /// 60 ms margin on each side so plosives and trailing tails stay intact.
    public static func trimSilence(_ pcm16: [Int16]) -> (samples: [Int16], rmsDb: Float, peakLinear: Float) {
        guard !pcm16.isEmpty else { return ([], -90, 0) }
        let win = 320 // 20 ms @ 16 kHz
        let numWin = pcm16.count / win
        guard numWin >= 4 else { return ([], -90, 0) }

        var rms = [Float](repeating: 0, count: numWin)
        var peak: Float = 0
        let invScale = 1.0 / (Double(win) * 1_073_741_824.0) // 32768^2
        for w in 0..<numWin {
            let base = w * win
            var sumSq: Int64 = 0
            for i in 0..<win {
                let v = Int64(pcm16[base + i])
                sumSq &+= v &* v
            }
            let r = Float(sqrt(Double(sumSq) * invScale))
            rms[w] = r
            if r > peak { peak = r }
        }
        guard peak >= 0.008 else {
            return ([], Float(20.0 * log10(max(Double(peak), 1e-6))), peak)
        }
        let thr = max(peak * 0.14, 0.005)
        guard let first = rms.firstIndex(where: { $0 >= thr }),
              let last = rms.lastIndex(where: { $0 >= thr }) else {
            return ([], -90, peak)
        }
        let startIdx = max(0, (first - 3) * win)
        let endIdx = min(pcm16.count, (last + 4) * win)
        var slice = Array(pcm16[startIdx..<endIdx])
        if slice.count > maxInputSamples {
            slice = Array(slice.suffix(maxInputSamples))
        }
        var sumSq: Int64 = 0
        for v in slice {
            let x = Int64(v)
            sumSq &+= x &* x
        }
        let meanSq = Double(sumSq) / (Double(slice.count) * 1_073_741_824.0)
        let rmsDb = Float(10.0 * log10(max(meanSq, 1e-12)))
        return (slice, rmsDb, peak)
    }

    /// Computes a 512-d L2-normalized speaker embedding from 16 kHz mono Int16 PCM.
    public func embed(pcm16: [Int16], trim: Bool = true) async throws -> (embedding: [Float], rmsDb: Float, voicedSamples: Int) {
        try await withCheckedThrowingContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: SpeakerVerifierError.inferenceFailed("Verifier deallocated"))
                    return
                }
                do {
                    let res = try self.embedLocked(pcm16: pcm16, trim: trim)
                    cont.resume(returning: res)
                } catch {
                    cont.resume(throwing: error)
                }
            }
        }
    }

    public func verify(
        pcm16: [Int16],
        threshold: Float,
        preferredDevice: String? = nil
    ) async -> SpeakerVerificationResult {
        let vp = voiceprint
        guard !vp.isEmpty else { return .notEnrolled }
        guard isModelInstalled else { return .modelNotInstalled }

        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let res = try await embed(pcm16: pcm16, trim: true)
            let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
            let sim = vp.similarity(to: res.embedding, preferredDevice: preferredDevice)
            if sim.score >= threshold {
                return .accepted(score: sim.score, threshold: threshold, durationMs: ms)
            } else {
                return .rejected(score: sim.score, threshold: threshold, durationMs: ms)
            }
        } catch SpeakerVerifierError.speechTooShort(let voicedMs) {
            return .tooShort(voicedMs: voicedMs)
        } catch SpeakerVerifierError.speechTooQuiet {
            return .tooShort(voicedMs: 0)
        } catch SpeakerVerifierError.modelNotInstalled {
            return .modelNotInstalled
        } catch {
            return .failed(error.localizedDescription)
        }
    }

    public func enroll(pcm16: [Int16], deviceName: String) async throws -> SpeakerEnrollmentOutcome {
        let res = try await embed(pcm16: pcm16, trim: true)
        let voicedSec = Double(res.voicedSamples) / Double(KaldiFbank.sampleRate)
        let sample = VoiceSample(
            deviceName: deviceName,
            durationSeconds: voicedSec,
            rmsDb: res.rmsDb,
            embedding: res.embedding
        )
        let (consistency, total, updated): (Float?, Int, Voiceprint) = stateLock.withLock {
            if _voiceprint.modelID != Self.modelID {
                _voiceprint = Voiceprint(modelID: Self.modelID, samples: [])
            }
            let cons = _voiceprint.samples.isEmpty
                ? nil
                : _voiceprint.similarity(to: res.embedding, preferredDevice: deviceName).centroidScore
            _voiceprint.samples.append(sample)
            if _voiceprint.samples.count > Self.maxSampleCount {
                _voiceprint.samples.removeFirst(_voiceprint.samples.count - Self.maxSampleCount)
            }
            return (cons, _voiceprint.samples.count, _voiceprint)
        }

        try Self.saveVoiceprintToDisk(updated, url: voiceprintURL)
        return SpeakerEnrollmentOutcome(
            sample: sample,
            totalCount: total,
            consistencyWithExisting: consistency,
            voicedSeconds: voicedSec
        )
    }

    public func removeLastSample() throws {
        var updated: Voiceprint
        stateLock.lock()
        guard !_voiceprint.samples.isEmpty else {
            stateLock.unlock()
            return
        }
        _voiceprint.samples.removeLast()
        updated = _voiceprint
        stateLock.unlock()
        if updated.isEmpty {
            try? FileManager.default.removeItem(at: voiceprintURL)
        } else {
            try Self.saveVoiceprintToDisk(updated, url: voiceprintURL)
        }
    }

    public func clearVoiceprint() {
        stateLock.lock()
        _voiceprint = Voiceprint(modelID: Self.modelID, samples: [])
        stateLock.unlock()
        try? FileManager.default.removeItem(at: voiceprintURL)
        unloadModel()
    }

    // MARK: - Model download & on-device Core ML compilation

    /// Downloads the pinned Apache-2.0 CAM++ Core ML model once, verifies SHA-256, extracts it,
    /// and compiles `.mlpackage` -> `.mlmodelc` on-device (no Xcode / `coremlc` CLI required).
    public func downloadAndInstallModel(
        progress: @escaping @Sendable (Double, String) -> Void
    ) async throws -> URL {
        if let existing = resolveModelURL(), existing.pathExtension == "mlmodelc" {
            progress(1.0, "Model ready")
            return existing
        }

        progress(0.02, "Downloading voice model (6.6 MB)…")
        let tempZip = try await Self.downloadFileWithProgress(from: Self.modelDownloadURL) { frac in
            progress(0.02 + 0.78 * frac, String(format: "Downloading voice model… %d%%", Int(frac * 100)))
        }
        defer { try? FileManager.default.removeItem(at: tempZip) }

        progress(0.82, "Verifying SHA-256 checksum…")
        let actualSHA = try Self.sha256Hex(of: tempZip)
        guard actualSHA == Self.modelZipSHA256 else {
            throw SpeakerVerifierError.checksumMismatch(expected: Self.modelZipSHA256, actual: actualSHA)
        }

        let fm = FileManager.default
        let workDir = fm.temporaryDirectory.appendingPathComponent("wakedive-sv-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: workDir) }

        progress(0.86, "Extracting model…")
        try await Self.extractZip(tempZip, to: workDir)

        let pkgURL = workDir.appendingPathComponent("speaker_id.mlpackage", isDirectory: true)
        guard fm.fileExists(atPath: pkgURL.appendingPathComponent("Manifest.json").path) else {
            throw SpeakerVerifierError.archiveInvalid("Missing speaker_id.mlpackage/Manifest.json")
        }

        progress(0.90, "Compiling Core ML model on-device…")
        let compiledTemp = try await MLModel.compileModel(at: pkgURL)
        defer { try? fm.removeItem(at: compiledTemp) }

        let destDir = Self.defaultCompiledModelURL.deletingLastPathComponent()
        try Self.ensureSupportDirectory(destDir)
        let dest = Self.defaultCompiledModelURL
        let staging = destDir.appendingPathComponent("speaker_id.mlmodelc.tmp-\(UUID().uuidString)", isDirectory: true)
        try? fm.removeItem(at: staging)
        try fm.copyItem(at: compiledTemp, to: staging)
        if fm.fileExists(atPath: dest.path) {
            _ = try fm.replaceItemAt(dest, withItemAt: staging)
        } else {
            try fm.moveItem(at: staging, to: dest)
        }

        unloadModel()
        progress(1.0, "Model ready")
        WakeDiveLog.write("Installed Voice Match model at \(dest.path)")
        return dest
    }

    // MARK: - Internal inference

    private func loadModelLocked() throws -> MLModel {
        guard let url = resolveModelURL() else {
            throw SpeakerVerifierError.modelNotInstalled
        }
        if let cached = cachedModel, cachedModelPath == url.path {
            return cached
        }
        let loadURL: URL
        if url.pathExtension == "mlmodelc" {
            loadURL = url
        } else {
            let compiled = try MLModel.compileModel(at: url)
            let dest = Self.defaultCompiledModelURL
            let fm = FileManager.default
            if customModelURL == nil {
                try Self.ensureSupportDirectory(dest.deletingLastPathComponent())
                let staging = dest.deletingLastPathComponent().appendingPathComponent("speaker_id.mlmodelc.tmp-\(UUID().uuidString)")
                try? fm.removeItem(at: staging)
                try fm.copyItem(at: compiled, to: staging)
                try? fm.removeItem(at: compiled)
                if fm.fileExists(atPath: dest.path) {
                    _ = try fm.replaceItemAt(dest, withItemAt: staging)
                } else {
                    try fm.moveItem(at: staging, to: dest)
                }
                loadURL = dest
            } else {
                loadURL = compiled
            }
        }
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: loadURL, configuration: cfg)
        cachedModel = model
        cachedModelPath = url.path
        return model
    }

    private func embedLocked(pcm16: [Int16], trim: Bool) throws -> (embedding: [Float], rmsDb: Float, voicedSamples: Int) {
        let clip: [Int16]
        let rmsDb: Float
        if trim {
            let t = Self.trimSilence(pcm16)
            if t.peakLinear < 0.008 {
                throw SpeakerVerifierError.speechTooQuiet
            }
            if t.samples.count < Self.minVoicedSamples {
                let ms = t.samples.count * 1000 / KaldiFbank.sampleRate
                throw SpeakerVerifierError.speechTooShort(voicedMs: ms)
            }
            clip = t.samples
            rmsDb = t.rmsDb
        } else {
            guard pcm16.count >= Self.minVoicedSamples else {
                throw SpeakerVerifierError.speechTooShort(voicedMs: pcm16.count * 1000 / KaldiFbank.sampleRate)
            }
            clip = pcm16.count > Self.maxInputSamples ? Array(pcm16.suffix(Self.maxInputSamples)) : pcm16
            var sumSq: Int64 = 0
            for v in clip { let x = Int64(v); sumSq &+= x &* x }
            rmsDb = Float(10.0 * log10(max(Double(sumSq) / (Double(clip.count) * 1_073_741_824.0), 1e-12)))
        }

        let fb = KaldiFbank.extract(pcm16: clip, applyCMN: true)
        let frames = min(fb.frames, Self.maxModelFrames)
        guard frames >= Self.minModelFrames else {
            throw SpeakerVerifierError.speechTooShort(voicedMs: frames * 10)
        }

        let model = try loadModelLocked()
        let arr = try MLMultiArray(shape: [1, NSNumber(value: frames), 80], dataType: .float32)
        let count = frames * KaldiFbank.numBins
        let dst = arr.dataPointer.assumingMemoryBound(to: Float.self)
        fb.data.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            dst.update(from: base, count: count)
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: ["feats": MLFeatureValue(multiArray: arr)])
        let out = try model.prediction(from: provider)
        guard let embArr = out.featureValue(for: "embedding")?.multiArrayValue else {
            throw SpeakerVerifierError.inferenceFailed("Missing 'embedding' output")
        }
        let n = embArr.count
        guard n == Self.embeddingDim else {
            throw SpeakerVerifierError.inferenceFailed("Unexpected embedding dim \(n)")
        }
        var vec = [Float](repeating: 0, count: n)
        if embArr.dataType == .float32 {
            let ptr = embArr.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<n { vec[i] = ptr[i] }
        } else {
            for i in 0..<n { vec[i] = embArr[i].floatValue }
        }
        guard vec.allSatisfy({ $0.isFinite }) else {
            throw SpeakerVerifierError.inferenceFailed("Non-finite embedding output")
        }
        return (Voiceprint.l2Normalize(vec), rmsDb, clip.count)
    }

    // MARK: - Persistence & file helpers

    private static func ensureSupportDirectory(_ url: URL) throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) {
            try fm.createDirectory(at: url, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        }
    }

    public static func loadVoiceprintFromDisk(url: URL = defaultVoiceprintURL) -> Voiceprint {
        guard let data = try? Data(contentsOf: url),
              let vp = try? JSONDecoder().decode(Voiceprint.self, from: data),
              vp.modelID == modelID else {
            return Voiceprint(modelID: modelID, samples: [])
        }
        return vp
    }

    public static func saveVoiceprintToDisk(_ vp: Voiceprint, url: URL = defaultVoiceprintURL) throws {
        try ensureSupportDirectory(url.deletingLastPathComponent())
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(vp)
        try data.write(to: url, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    private static func sha256Hex(of fileURL: URL) throws -> String {
        let fh = try FileHandle(forReadingFrom: fileURL)
        defer { try? fh.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            let chunk = fh.readData(ofLength: 256 * 1024)
            if chunk.isEmpty { return false }
            hasher.update(data: chunk)
            return true
        }) {}
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func extractZip(_ zipURL: URL, to destDir: URL) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            proc.arguments = ["-x", "-k", zipURL.path, destDir.path]
            let errPipe = Pipe()
            proc.standardError = errPipe
            proc.terminationHandler = { p in
                if p.terminationStatus == 0 {
                    cont.resume()
                } else {
                    let msg = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? "ditto exit \(p.terminationStatus)"
                    cont.resume(throwing: SpeakerVerifierError.archiveInvalid(msg.trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
            do {
                try proc.run()
            } catch {
                cont.resume(throwing: error)
            }
        }
    }

    private static func downloadFileWithProgress(
        from url: URL,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws -> URL {
        final class Delegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
            let onProgress: @Sendable (Double) -> Void
            var continuation: CheckedContinuation<URL, Error>?
            var finished = false
            let lock = NSLock()

            init(onProgress: @escaping @Sendable (Double) -> Void) {
                self.onProgress = onProgress
            }

            func complete(_ result: Result<URL, Error>) {
                lock.lock()
                if finished { lock.unlock(); return }
                finished = true
                let cont = continuation
                continuation = nil
                lock.unlock()
                cont?.resume(with: result)
            }

            func urlSession(
                _ session: URLSession,
                downloadTask: URLSessionDownloadTask,
                didWriteData bytesWritten: Int64,
                totalBytesWritten: Int64,
                totalBytesExpectedToWrite: Int64
            ) {
                let denom = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : SpeakerVerifier.modelZipBytes
                let frac = min(1.0, max(0.0, Double(totalBytesWritten) / Double(max(1, denom))))
                onProgress(frac)
            }

            func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
                if let http = downloadTask.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                    complete(.failure(SpeakerVerifierError.downloadFailed("HTTP \(http.statusCode)")))
                    return
                }
                let dst = FileManager.default.temporaryDirectory.appendingPathComponent("wakedive-sv-\(UUID().uuidString).zip")
                do {
                    try FileManager.default.moveItem(at: location, to: dst)
                    complete(.success(dst))
                } catch {
                    complete(.failure(error))
                }
            }

            func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
                if let error {
                    complete(.failure(SpeakerVerifierError.downloadFailed(error.localizedDescription)))
                }
            }
        }

        let delegate = Delegate(onProgress: onProgress)
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 300
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        return try await withCheckedThrowingContinuation { cont in
            delegate.continuation = cont
            let task = session.downloadTask(with: url)
            task.resume()
        }
    }
}
