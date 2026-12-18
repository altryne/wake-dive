import Foundation

/// Lightweight rotating file logger at `~/Library/Logs/WakeDive.log` (max ~512 KB).
/// Only called on lifecycle events, wake triggers, Stage-2 checks, and errors — never in the audio hot path.
public enum WakeDiveLog {
    private static let queue = DispatchQueue(label: "com.altryne.wakedive.log", qos: .background)
    private static let maxBytes: UInt64 = 512 * 1024
    private static let formatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()

    public static let fileURL: URL = {
        let logs = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs", isDirectory: true)
        return logs.appendingPathComponent("WakeDive.log")
    }()

    public static func write(_ message: String) {
        let ts = formatter.string(from: Date())
        let line = "[\(ts)] \(message)\n"
        NSLog("[WakeDive] %@", message)
        queue.async {
            let fm = FileManager.default
            let dir = fileURL.deletingLastPathComponent()
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
            if let attrs = try? fm.attributesOfItem(atPath: fileURL.path),
               let size = attrs[.size] as? UInt64, size > maxBytes {
                let backup = fileURL.appendingPathExtension("old")
                try? fm.removeItem(at: backup)
                try? fm.moveItem(at: fileURL, to: backup)
            }
            guard let data = line.data(using: .utf8) else { return }
            if fm.fileExists(atPath: fileURL.path),
               let fh = try? FileHandle(forWritingTo: fileURL) {
                defer { try? fh.close() }
                _ = try? fh.seekToEnd()
                try? fh.write(contentsOf: data)
            } else {
                try? data.write(to: fileURL)
            }
        }
    }
}
