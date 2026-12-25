import CryptoKit
import Darwin
import Foundation

// WDV2: magic, Unix seconds (UInt64 LE), exact JSON bytes, HMAC-SHA256.
// Sign the wire bytes so Swift and Blood need not serialize JSON identically.
struct PeerEnvelope {
    private let key: SymmetricKey
    private var seen: [Data: UInt64] = [:]

    init?(_ code: String) {
        guard code.utf8.count == 64,
              code.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else { return nil }
        key = SymmetricKey(data: Data(code.utf8))
    }

    func seal(_ body: Data, now: UInt64) -> Data {
        var packet = Data("WDV2".utf8)
        withUnsafeBytes(of: now.littleEndian) { packet.append(contentsOf: $0) }
        packet.append(body)
        packet.append(contentsOf: HMAC<SHA256>.authenticationCode(for: packet, using: key))
        return packet
    }

    mutating func open(_ packet: Data, now: UInt64) -> Data? {
        guard (45...512).contains(packet.count), packet.starts(with: "WDV2".utf8) else { return nil }
        let sent = packet.dropFirst(4).prefix(8).reversed().reduce(UInt64(0)) { ($0 << 8) | UInt64($1) }
        guard max(sent, now) - min(sent, now) <= 5 else { return nil }
        let tag = Data(packet.suffix(32))
        guard HMAC<SHA256>.isValidAuthenticationCode(tag, authenticating: packet.dropLast(32), using: key),
              seen[tag] == nil else { return nil }
        seen = seen.filter { $0.value >= now }
        guard seen.count < 512 else { return nil }
        seen[tag] = sent + 5
        return Data(packet.dropFirst(12).dropLast(32))
    }
}

public enum PeerPairing {
    private static var file: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("WakeDive/lan-key-v2")
    }

    static func load() -> PeerEnvelope? {
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { return nil }
        return PeerEnvelope(text)
    }

    public static var configured: Bool { load() != nil }

    public static func newCode() -> String {
        SymmetricKey(size: .bits256).withUnsafeBytes { $0.map { String(format: "%02x", $0) }.joined() }
    }

    public static func save(_ code: String) -> Bool {
        guard PeerEnvelope(code) != nil else { return false }
        let fm = FileManager.default
        let dir = file.deletingLastPathComponent()
        let tmp = dir.appendingPathComponent(UUID().uuidString)
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: tmp) }
            guard fm.createFile(atPath: tmp.path, contents: Data(code.utf8),
                                attributes: [.posixPermissions: 0o600]) else { return false }
            return rename(tmp.path, file.path) == 0
        } catch { return false }
    }

    public static func eligible(listening: Bool, training: Bool, requiresVoice: Bool, voiceReady: Bool) -> Bool {
        listening && !training && (!requiresVoice || voiceReady)
    }
}
