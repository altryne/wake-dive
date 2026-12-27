import Darwin
import Foundation

public enum FalsePositiveCategory: String, Codable, CaseIterable, Identifiable, Sendable {
    case myVoice = "My voice"
    case otherPerson = "Other person"
    case media = "Video / TV"
    case noise = "Noise / music"
    case call = "Call"

    public var id: String { rawValue }
}

/// Snapshot of a recent automatic wake trigger held strictly in memory until the user
/// explicitly saves it as a false positive. Never written to disk automatically.
public struct RecentWakeEvent: Equatable, Identifiable, Sendable {
    public let id: String
    public let timestamp: Date
    public let stage1Score: Float
    public let stage1Cutoff: Float
    public let peakRmsDb: Float
    public let voiceMatchScore: Float?
    public let voiceMatchThreshold: Float?
    public let speechTranscript: String?
    public let speechStatus: String
    public let deviceName: String?
    public let frontmostApp: String?
    public let outcome: String
    public let pcm16: [Int16]

    public var durationSeconds: Double {
        Double(pcm16.count) / 16_000.0
    }

    public init(
        id: String = String(UUID().uuidString.prefix(8)).lowercased(),
        timestamp: Date = Date(),
        stage1Score: Float,
        stage1Cutoff: Float,
        peakRmsDb: Float,
        voiceMatchScore: Float? = nil,
        voiceMatchThreshold: Float? = nil,
        speechTranscript: String? = nil,
        speechStatus: String = "skipped",
        deviceName: String? = nil,
        frontmostApp: String? = nil,
        outcome: String = "",
        pcm16: [Int16] = []
    ) {
        self.id = id
        self.timestamp = timestamp
        self.stage1Score = stage1Score
        self.stage1Cutoff = stage1Cutoff
        self.peakRmsDb = peakRmsDb
        self.voiceMatchScore = voiceMatchScore
        self.voiceMatchThreshold = voiceMatchThreshold
        self.speechTranscript = speechTranscript
        self.speechStatus = speechStatus
        self.deviceName = deviceName
        self.frontmostApp = frontmostApp
        self.outcome = outcome
        self.pcm16 = pcm16
    }

    public func withOutcome(_ newOutcome: String) -> RecentWakeEvent {
        RecentWakeEvent(
            id: id,
            timestamp: timestamp,
            stage1Score: stage1Score,
            stage1Cutoff: stage1Cutoff,
            peakRmsDb: peakRmsDb,
            voiceMatchScore: voiceMatchScore,
            voiceMatchThreshold: voiceMatchThreshold,
            speechTranscript: speechTranscript,
            speechStatus: speechStatus,
            deviceName: deviceName,
            frontmostApp: frontmostApp,
            outcome: newOutcome,
            pcm16: pcm16
        )
    }

    /// Optional tuning hint when a single gate barely let this wake through.
    public var tuningHint: String? {
        if let sim = voiceMatchScore, let thr = voiceMatchThreshold, sim >= thr, sim - thr < 0.06 {
            let suggested = min(0.60, ((sim + 0.03) * 100).rounded() / 100)
            return String(format: "Voice Match barely passed (%.2f vs %.2f). Raising strictness to ~%.2f would have blocked this.", sim, thr, suggested)
        }
        if stage1Score >= stage1Cutoff, stage1Score - stage1Cutoff < 0.02, stage1Cutoff < 0.99 {
            return String(format: "Wake score barely passed (%.3f vs %.2f).", stage1Score, stage1Cutoff)
        }
        if speechStatus.hasPrefix("unavailable") {
            return "Speech double-check was unavailable (\(speechStatus))."
        }
        return nil
    }
}

/// User-confirmed false positive saved locally under
/// `~/Library/Application Support/WakeDive/FalsePositives/reports.jsonl` (`0600`).
public struct FalsePositiveReport: Codable, Equatable, Identifiable, Sendable {
    public static let currentVersion = 1

    public let version: Int
    public let id: String
    public let timestamp: Date
    public let manual: Bool
    public let appVersion: String
    public let backend: String
    public let modelName: String
    public let stage1Score: Float?
    public let stage1Cutoff: Float?
    public let peakRmsDb: Float?
    public let voiceMatchScore: Float?
    public let voiceMatchThreshold: Float?
    public let speechTranscript: String?
    public let speechStatus: String?
    public let deviceName: String?
    public let frontmostApp: String?
    public let outcome: String?
    public let category: FalsePositiveCategory?
    public let note: String
    public let audioFile: String?
    public let audioDurationSeconds: Double?

    public init(
        version: Int = FalsePositiveReport.currentVersion,
        id: String,
        timestamp: Date,
        manual: Bool,
        appVersion: String,
        backend: String,
        modelName: String,
        stage1Score: Float? = nil,
        stage1Cutoff: Float? = nil,
        peakRmsDb: Float? = nil,
        voiceMatchScore: Float? = nil,
        voiceMatchThreshold: Float? = nil,
        speechTranscript: String? = nil,
        speechStatus: String? = nil,
        deviceName: String? = nil,
        frontmostApp: String? = nil,
        outcome: String? = nil,
        category: FalsePositiveCategory? = nil,
        note: String = "",
        audioFile: String? = nil,
        audioDurationSeconds: Double? = nil
    ) {
        self.version = version
        self.id = id
        self.timestamp = timestamp
        self.manual = manual
        self.appVersion = appVersion
        self.backend = backend
        self.modelName = modelName
        self.stage1Score = stage1Score
        self.stage1Cutoff = stage1Cutoff
        self.peakRmsDb = peakRmsDb
        self.voiceMatchScore = voiceMatchScore
        self.voiceMatchThreshold = voiceMatchThreshold
        self.speechTranscript = speechTranscript
        self.speechStatus = speechStatus
        self.deviceName = deviceName
        self.frontmostApp = frontmostApp
        self.outcome = outcome
        self.category = category
        self.note = note
        self.audioFile = audioFile
        self.audioDurationSeconds = audioDurationSeconds
    }
}

/// Persists user-reported false positives (JSONL metadata + optional 16 kHz mono PCM16 WAV clip)
/// strictly on-device with `0700` directory and `0600` file permissions.
public final class FalsePositiveStore: @unchecked Sendable {
    public static var defaultDirectory: URL {
        SpeakerVerifier.appSupportDirectory.appendingPathComponent("FalsePositives", isDirectory: true)
    }

    public let directory: URL
    public var reportsFileURL: URL {
        directory.appendingPathComponent("reports.jsonl", isDirectory: false)
    }

    private let lock = NSLock()

    public init(directory: URL = FalsePositiveStore.defaultDirectory) {
        self.directory = directory
    }

    public func count() -> Int {
        loadReports().count
    }

    /// Loads saved reports, newest first. Skips empty or malformed lines cleanly.
    public func loadReports() -> [FalsePositiveReport] {
        lock.withLock { loadReportsLocked() }
    }

    public func save(
        event: RecentWakeEvent?,
        category: FalsePositiveCategory?,
        note: String,
        saveAudio: Bool,
        appVersion: String,
        backend: String,
        modelName: String
    ) throws -> FalsePositiveReport {
        try lock.withLock {
            try ensureDirectoryLocked()
            let now = event?.timestamp ?? Date()
            let id = event?.id ?? String(UUID().uuidString.prefix(8)).lowercased()
            let cleanedNote = note.trimmingCharacters(in: .whitespacesAndNewlines)

            var audioName: String? = nil
            var audioDur: Double? = nil
            if saveAudio, let pcm = event?.pcm16, !pcm.isEmpty {
                let stamp = Self.filenameTimestamp(now)
                let candidate = "\(stamp)_\(Self.sanitizeID(id)).wav"
                let wavURL = directory.appendingPathComponent(candidate, isDirectory: false)
                let wavData = Self.encodeWAV(pcm16: pcm, sampleRate: 16_000)
                try Self.writePrivateAtomically(wavData, to: wavURL, in: directory)
                audioName = candidate
                audioDur = Double(pcm.count) / 16_000.0
            }

            let report = FalsePositiveReport(
                id: id,
                timestamp: now,
                manual: event == nil,
                appVersion: appVersion,
                backend: backend,
                modelName: modelName,
                stage1Score: event?.stage1Score,
                stage1Cutoff: event?.stage1Cutoff,
                peakRmsDb: event?.peakRmsDb,
                voiceMatchScore: event?.voiceMatchScore,
                voiceMatchThreshold: event?.voiceMatchThreshold,
                speechTranscript: event?.speechTranscript,
                speechStatus: event?.speechStatus,
                deviceName: event?.deviceName,
                frontmostApp: event?.frontmostApp,
                outcome: event?.outcome.isEmpty == true ? nil : event?.outcome,
                category: category,
                note: cleanedNote,
                audioFile: audioName,
                audioDurationSeconds: audioDur
            )

            let prior = loadReportsLocked()
            let replacedAudio = prior.filter { $0.id == id }.compactMap(\.audioFile)
            var existing = prior.reversed().filter { $0.id != id }
            existing.append(report)
            try writeReportsLocked(existing)
            for oldName in replacedAudio where oldName != audioName {
                if let oldURL = resolvedAudioURL(filename: oldName) {
                    try? FileManager.default.removeItem(at: oldURL)
                }
            }
            return report
        }
    }

    public func delete(id: String) throws {
        try lock.withLock {
            let current = loadReportsLocked()
            var removedAudio: [String] = []
            var kept: [FalsePositiveReport] = []
            for r in current.reversed() {
                if r.id == id {
                    if let f = r.audioFile { removedAudio.append(f) }
                } else {
                    kept.append(r)
                }
            }
            if kept.isEmpty {
                try? FileManager.default.removeItem(at: reportsFileURL)
            } else {
                try ensureDirectoryLocked()
                try writeReportsLocked(kept)
            }
            for name in removedAudio {
                if let url = resolvedAudioURL(filename: name) {
                    try? FileManager.default.removeItem(at: url)
                }
            }
        }
    }

    public func audioURL(for report: FalsePositiveReport) -> URL? {
        guard let name = report.audioFile, let url = resolvedAudioURL(filename: name) else { return nil }
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// Formats saved reports as compact, path-free Markdown suitable for pasting into notes or issues.
    public static func formatSummaryMarkdown(_ reports: [FalsePositiveReport]) -> String {
        guard !reports.isEmpty else { return "No false positives logged." }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        var lines: [String] = ["## Wake Dive False Positives (\(reports.count))", ""]
        for r in reports {
            var parts: [String] = ["`\(iso.string(from: r.timestamp))`"]
            if let s = r.stage1Score, let c = r.stage1Cutoff {
                parts.append(String(format: "wake %.3f (cutoff %.2f)", s, c))
            } else if r.manual {
                parts.append("manual")
            }
            if let v = r.voiceMatchScore, let vt = r.voiceMatchThreshold {
                parts.append(String(format: "voice %.3f (min %.2f)", v, vt))
            }
            if let db = r.peakRmsDb {
                parts.append(String(format: "%.1f dBFS", db))
            }
            if let t = r.speechTranscript, !t.isEmpty {
                parts.append("heard \"\(t)\"")
            } else if let st = r.speechStatus, st != "skipped" && !st.hasPrefix("accepted") {
                parts.append("speech: \(st)")
            }
            if let cat = r.category {
                parts.append("[\(cat.rawValue)]")
            }
            if !r.note.isEmpty {
                parts.append("\"\(r.note)\"")
            }
            if let audio = r.audioFile {
                parts.append("clip: `\(audio)`")
            }
            lines.append("- " + parts.joined(separator: " · "))
        }
        return lines.joined(separator: "\n")
    }

    /// Encodes mono signed 16-bit PCM into a standard 44-byte RIFF/WAVE payload.
    public static func encodeWAV(pcm16: [Int16], sampleRate: Int = 16_000) -> Data {
        let dataBytes = UInt32(pcm16.count * MemoryLayout<Int16>.size)
        let riffSize = 36 &+ dataBytes
        let sr = UInt32(sampleRate)
        let byteRate = sr &* 2
        var data = Data(capacity: 44 + Int(dataBytes))

        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var le = value.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        data.append(contentsOf: "RIFF".utf8)
        appendLE(riffSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendLE(UInt32(16))      // PCM chunk size
        appendLE(UInt16(1))       // PCM format
        appendLE(UInt16(1))       // mono
        appendLE(sr)
        appendLE(byteRate)
        appendLE(UInt16(2))       // block align
        appendLE(UInt16(16))      // bits per sample
        data.append(contentsOf: "data".utf8)
        appendLE(dataBytes)

        pcm16.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            data.append(UnsafeBufferPointer(start: UnsafeRawPointer(base).assumingMemoryBound(to: UInt8.self), count: Int(dataBytes)))
        }
        return data
    }

    /// Overwrites an Int16 buffer's backing memory with zeros (for clearing transient audio from RAM).
    public static func zeroSamples(_ samples: inout [Int16]) {
        guard !samples.isEmpty else { return }
        samples.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset_s(base, raw.count, 0, raw.count)
        }
    }

    // MARK: - Private helpers

    private func resolvedAudioURL(filename: String) -> URL? {
        guard !filename.isEmpty,
              !filename.contains("/"),
              !filename.contains("\\"),
              filename != ".",
              filename != "..",
              filename.hasSuffix(".wav") else { return nil }
        return directory.appendingPathComponent(filename, isDirectory: false)
    }

    private func ensureDirectoryLocked() throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: directory.path) {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } else {
            try? fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: directory.path)
        }
    }

    private func loadReportsLocked() -> [FalsePositiveReport] {
        guard let raw = try? String(contentsOf: reportsFileURL, encoding: .utf8) else { return [] }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        var out: [FalsePositiveReport] = []
        for line in raw.split(whereSeparator: \.isNewline) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
            if let report = try? dec.decode(FalsePositiveReport.self, from: data) {
                out.append(report)
            }
        }
        return out.reversed().sorted { $0.timestamp > $1.timestamp }
    }

    private func writeReportsLocked(_ chronological: [FalsePositiveReport]) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        enc.dateEncodingStrategy = .iso8601
        var payload = Data()
        for r in chronological {
            let line = try enc.encode(r)
            payload.append(line)
            payload.append(0x0A)
        }
        try Self.writePrivateAtomically(payload, to: reportsFileURL, in: directory)
    }

    private static func writePrivateAtomically(_ data: Data, to destination: URL, in directory: URL) throws {
        let fm = FileManager.default
        let tmp = directory.appendingPathComponent(".tmp-\(UUID().uuidString)", isDirectory: false)
        defer { try? fm.removeItem(at: tmp) }
        guard fm.createFile(atPath: tmp.path, contents: data, attributes: [.posixPermissions: 0o600]) else {
            throw NSError(domain: "FalsePositiveStore", code: 1, userInfo: [NSLocalizedDescriptionKey: "Could not create \(destination.lastPathComponent)"])
        }
        guard rename(tmp.path, destination.path) == 0 else {
            let code = errno
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(code), userInfo: [NSLocalizedDescriptionKey: "Could not write \(destination.lastPathComponent)"])
        }
    }

    private static func filenameTimestamp(_ date: Date) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f.string(from: date).replacingOccurrences(of: ":", with: "-")
    }

    private static func sanitizeID(_ id: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
        let cleaned = String(id.unicodeScalars.filter { allowed.contains($0) })
        return cleaned.isEmpty ? String(UUID().uuidString.prefix(8)).lowercased() : cleaned
    }
}
