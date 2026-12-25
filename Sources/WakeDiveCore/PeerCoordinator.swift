import BloodWake
import Darwin
import Foundation
import IOKit

public enum SystemIdle {
    /// Returns seconds since the last keyboard, mouse, trackpad, or HID input event
    /// using IOKit's `IOHIDSystem.HIDIdleTime` (no special permissions required).
    public static func secondsSinceLastInput() -> Double? {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOHIDSystem"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        guard let prop = IORegistryEntryCreateCFProperty(
            service,
            "HIDIdleTime" as CFString,
            kCFAllocatorDefault,
            0
        )?.takeRetainedValue() else {
            return nil
        }
        if let num = prop as? NSNumber {
            let s = num.doubleValue / 1_000_000_000.0
            return s.isFinite && s >= 0 ? s : nil
        }
        if let data = prop as? Data, data.count >= MemoryLayout<UInt64>.size {
            let ns = data.withUnsafeBytes { $0.load(as: UInt64.self) }
            return Double(ns) / 1_000_000_000.0
        }
        return nil
    }
}

public enum PeerMessageKind: String, Codable, Equatable {
    case probe
    case status
    case armed
    case claim
    case cancel
}

public struct PeerMessage: Codable, Equatable {
    public static let protocolVersion = 2

    public let v: Int
    public let kind: PeerMessageKind
    public let deviceID: String
    public let seq: UInt32
    public let idleSeconds: Double
    public let peakRmsDb: Float
    public let displayAvailable: Bool
    public let skydiveListening: Bool
    public let recentlyClaimed: Bool
    public let currentlyVerifying: Bool

    public init(
        kind: PeerMessageKind,
        deviceID: String,
        seq: UInt32,
        idleSeconds: Double,
        peakRmsDb: Float,
        displayAvailable: Bool,
        skydiveListening: Bool,
        recentlyClaimed: Bool,
        currentlyVerifying: Bool
    ) {
        self.v = Self.protocolVersion
        self.kind = kind
        self.deviceID = deviceID
        self.seq = seq
        self.idleSeconds = idleSeconds
        self.peakRmsDb = peakRmsDb
        self.displayAvailable = displayAvailable
        self.skydiveListening = skydiveListening
        self.recentlyClaimed = recentlyClaimed
        self.currentlyVerifying = currentlyVerifying
    }
}

public struct PeerSnapshot: Equatable {
    public let message: PeerMessage
    public let receivedAt: Double // monotonic CFAbsoluteTime

    public init(message: PeerMessage, receivedAt: Double) {
        self.message = message
        self.receivedAt = receivedAt
    }
}

public enum PeerDecision: Equatable, Sendable {
    case proceed(reason: String)
    case waitForPeer(deviceID: String, reason: String)
    case suppress(reason: String)
}

public struct LocalPeerStatus {
    public let idleSeconds: Double
    public let peakRmsDb: Float
    public let displayAvailable: Bool
    public let skydiveListening: Bool
    public let recentlyClaimed: Bool
    public let currentlyVerifying: Bool

    public init(
        idleSeconds: Double,
        peakRmsDb: Float,
        displayAvailable: Bool,
        skydiveListening: Bool,
        recentlyClaimed: Bool,
        currentlyVerifying: Bool
    ) {
        self.idleSeconds = idleSeconds
        self.peakRmsDb = peakRmsDb
        self.displayAvailable = displayAvailable
        self.skydiveListening = skydiveListening
        self.recentlyClaimed = recentlyClaimed
        self.currentlyVerifying = currentlyVerifying
    }
}

/// Pure, deterministic election rules shared by the active fast path and dormant LAN probe.
public enum PeerElection {
    public static func peakRmsDb(_ pcm: [Int16]) -> Float {
        wd_peer_db(pcm, pcm.count)
    }

    /// Returns true if `peer` strictly outranks `self` for handling a simultaneous wake.
    public static func peerOutranksSelf(
        myID: String,
        myIdle: Double,
        myPeakDb: Float,
        peer: PeerMessage,
        activeWindowSeconds: Double
    ) -> Bool {
        if !peer.displayAvailable {
            return false
        }
        return wd_outranks(myIdle, myPeakDb, peer.idleSeconds, peer.peakRmsDb,
                            activeWindowSeconds, peer.deviceID < myID ? 1 : 0) == 1
    }

    public static func decide(
        myID: String,
        myIdle: Double,
        myPeakDb: Float,
        activeWindowSeconds: Double,
        isDormantProbe: Bool,
        peers: [PeerSnapshot],
        now: Double
    ) -> PeerDecision {
        // 1. Suppress immediately if a peer already has Skydive listening or just claimed a wake.
        for snap in peers {
            let age = now - snap.receivedAt
            let m = snap.message
            if wd_peer_action(age, (m.skydiveListening || m.recentlyClaimed || m.kind == .claim) ? 1 : 0, 0, 0, 0) == 3 {
                return .suppress(reason: "peer \(m.deviceID.prefix(6)) already triggered Skydive")
            }
        }

        // 2. If a higher-priority peer is actively verifying the same wake, wait briefly for its outcome.
        var bestWaiting: PeerMessage?
        for snap in peers {
            let age = now - snap.receivedAt
            let m = snap.message
            guard wd_peer_action(age, 0, ((m.kind == .armed || m.currentlyVerifying) && m.kind != .cancel) ? 1 : 0, 1, 0) == 2 else { continue }
            if peerOutranksSelf(
                myID: myID,
                myIdle: myIdle,
                myPeakDb: myPeakDb,
                peer: m,
                activeWindowSeconds: activeWindowSeconds
            ) {
                if let existing = bestWaiting {
                    if peerOutranksSelf(
                        myID: existing.deviceID,
                        myIdle: existing.idleSeconds,
                        myPeakDb: existing.peakRmsDb,
                        peer: m,
                        activeWindowSeconds: activeWindowSeconds
                    ) {
                        bestWaiting = m
                    }
                } else {
                    bestWaiting = m
                }
            }
        }
        if let winner = bestWaiting {
            return .waitForPeer(
                deviceID: winner.deviceID,
                reason: "waiting on higher-priority peer \(winner.deviceID.prefix(6)) (idle \(Int(winner.idleSeconds))s)"
            )
        }

        // 3. Dormant Mac (> active window) yields to any awake peer used within the active window,
        //    even if that peer didn't hear the wake phrase (e.g. shared monitor or quieter mic).
        if isDormantProbe && myIdle > activeWindowSeconds {
            for snap in peers {
                let age = now - snap.receivedAt
                let m = snap.message
                if wd_peer_action(age, 0, 0, 0, (m.displayAvailable && m.idleSeconds <= activeWindowSeconds) ? 1 : 0) == 1 {
                    return .suppress(reason: "peer \(m.deviceID.prefix(6)) was active \(Int(m.idleSeconds))s ago")
                }
            }
        }

        return .proceed(reason: isDormantProbe ? "no active peer on LAN" : "active on this Mac (idle \(Int(myIdle))s)")
    }
}

/// Zero-idle-CPU LAN coordinator using a single non-blocking UDP socket (`DispatchSourceRead`).
/// Wakes only when a peer packet arrives or when this Mac actually hears "Hey Skydive".
/// Fails open if offline or if macOS Local Network permission is denied.
public final class PeerCoordinator: @unchecked Sendable {
    public static let multicastGroup = "239.255.77.87"
    public static let port: UInt16 = 47891
    private var envelope = PeerPairing.load()
    private static let maxPacketBytes = 512
    private static let deviceIDKey = "com.altryne.wakedive.deviceID"

    public let deviceID: String
    private let bindPort: UInt16
    public var statusProvider: (() -> LocalPeerStatus)?

    private let queue = DispatchQueue(label: "com.altryne.wakedive.peer-coord", qos: .utility)
    private var sockFD: Int32 = -1
    private var readSource: DispatchSourceRead?
    private var started = false
    private var seq: UInt32 = 0
    private var lastClaimSentAt: Double = -.infinity
    private var peers: [String: PeerSnapshot] = [:]
    private var lastSeqByPeer: [String: UInt32] = [:]
    private var waiters: [(UUID, () -> Void)] = []
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    public var paired: Bool { queue.sync { envelope != nil } }

    public var hasRecentlyClaimed: Bool {
        queue.sync { CFAbsoluteTimeGetCurrent() - lastClaimSentAt <= 6.0 }
    }

    public init(defaults: UserDefaults = .standard, ephemeral: Bool = false) {
        self.bindPort = ephemeral ? 0 : Self.port
        if ephemeral {
            self.deviceID = "cli-\(UUID().uuidString)"
        } else if let existing = defaults.string(forKey: Self.deviceIDKey), !existing.isEmpty {
            self.deviceID = existing
        } else {
            let fresh = UUID().uuidString
            defaults.set(fresh, forKey: Self.deviceIDKey)
            self.deviceID = fresh
        }
    }

    deinit {
        stop()
    }

    public func reloadPairing() {
        queue.sync {
            envelope = PeerPairing.load()
            peers.removeAll()
            lastSeqByPeer.removeAll()
            lastClaimSentAt = -.infinity
            if started && sockFD < 0 { openSocketLocked() }
        }
    }

    public func start() {
        queue.async { [weak self] in
            guard let self else { return }
            self.started = true
            self.openSocketLocked()
        }
    }

    public func rebind() {
        queue.async { [weak self] in
            guard let self, self.started else { return }
            self.closeSocketLocked()
            self.openSocketLocked()
        }
    }

    public func stop() {
        queue.sync {
            started = false
            closeSocketLocked()
            let pending = waiters
            waiters.removeAll()
            for (_, cb) in pending { cb() }
        }
    }

    public func broadcastArmed(idleSeconds: Double, peakRmsDb: Float) {
        queue.async { [weak self] in
            self?.sendLocked(kind: .armed, idleOverride: idleSeconds, peakOverride: peakRmsDb, verifyingOverride: true)
        }
    }

    public func broadcastClaim(idleSeconds: Double, peakRmsDb: Float) {
        queue.async { [weak self] in
            guard let self else { return }
            self.lastClaimSentAt = CFAbsoluteTimeGetCurrent()
            self.sendLocked(kind: .claim, idleOverride: idleSeconds, peakOverride: peakRmsDb, verifyingOverride: false)
        }
    }

    public func broadcastCancel() {
        queue.async { [weak self] in
            self?.sendLocked(kind: .cancel, idleOverride: nil, peakOverride: nil, verifyingOverride: false)
        }
    }

    /// Zero-delay decision for the active fast path (`idle <= activeWindowSeconds`).
    public func decideImmediately(myIdle: Double, myPeakDb: Float, activeWindowSeconds: Double) -> PeerDecision {
        queue.sync {
            let now = CFAbsoluteTimeGetCurrent()
            pruneStaleLocked(now: now)
            return PeerElection.decide(
                myID: deviceID,
                myIdle: myIdle,
                myPeakDb: myPeakDb,
                activeWindowSeconds: activeWindowSeconds,
                isDormantProbe: false,
                peers: Array(peers.values),
                now: now
            )
        }
    }

    /// Sends two UDP `probe` packets (`t=0` and `t=80 ms`) and waits up to `waitSeconds`
    /// (exiting early if a peer claims or reports active) before electing a winner.
    public func probeAndDecide(
        myIdle: Double,
        myPeakDb: Float,
        activeWindowSeconds: Double,
        waitSeconds: Double = 0.25
    ) async -> PeerDecision {
        let initial = decideImmediately(myIdle: myIdle, myPeakDb: myPeakDb, activeWindowSeconds: activeWindowSeconds)
        if case .suppress = initial {
            return initial
        }

        queue.async { [weak self] in
            guard let self else { return }
            if self.sockFD < 0 { self.openSocketLocked() }
            self.sendLocked(kind: .probe, idleOverride: myIdle, peakOverride: myPeakDb, verifyingOverride: nil)
        }

        let retryWork = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.sendLocked(kind: .probe, idleOverride: myIdle, peakOverride: myPeakDb, verifyingOverride: nil)
        }
        queue.asyncAfter(deadline: .now() + 0.08, execute: retryWork)

        let deadline = CFAbsoluteTimeGetCurrent() + max(0.05, waitSeconds)
        while CFAbsoluteTimeGetCurrent() < deadline {
            let current = currentDecision(
                myIdle: myIdle,
                myPeakDb: myPeakDb,
                activeWindowSeconds: activeWindowSeconds,
                isDormantProbe: true
            )
            if case .suppress = current {
                retryWork.cancel()
                return current
            }
            let remaining = deadline - CFAbsoluteTimeGetCurrent()
            if remaining <= 0.005 { break }
            await waitForNextPacket(timeoutSeconds: remaining)
        }
        retryWork.cancel()

        return currentDecision(
            myIdle: myIdle,
            myPeakDb: myPeakDb,
            activeWindowSeconds: activeWindowSeconds,
            isDormantProbe: true
        )
    }

    /// Waits up to `timeoutSeconds` for a higher-priority `armed` peer to send `claim` or `cancel`.
    public func waitForPeerResolution(
        peerID: String,
        myIdle: Double,
        myPeakDb: Float,
        activeWindowSeconds: Double,
        isDormantProbe: Bool,
        timeoutSeconds: Double = 0.65
    ) async -> PeerDecision {
        let deadline = CFAbsoluteTimeGetCurrent() + max(0.1, timeoutSeconds)
        while CFAbsoluteTimeGetCurrent() < deadline {
            let decision = currentDecision(
                myIdle: myIdle,
                myPeakDb: myPeakDb,
                activeWindowSeconds: activeWindowSeconds,
                isDormantProbe: isDormantProbe
            )
            switch decision {
            case .suppress:
                return decision
            case .proceed:
                return decision
            case .waitForPeer(let otherID, _):
                let peerDone = queue.sync { peers[peerID]?.message.kind == .cancel }
                if peerDone && otherID != peerID {
                    return decision
                }
            }
            let remaining = deadline - CFAbsoluteTimeGetCurrent()
            if remaining <= 0.005 { break }
            await waitForNextPacket(timeoutSeconds: remaining)
        }
        // Peer neither claimed nor canceled in time; re-check once and fail open.
        let final = currentDecision(
            myIdle: myIdle,
            myPeakDb: myPeakDb,
            activeWindowSeconds: activeWindowSeconds,
            isDormantProbe: isDormantProbe
        )
        if case .suppress = final { return final }
        return .proceed(reason: "peer \(peerID.prefix(6)) did not claim in time")
    }

    /// Sends a one-shot LAN probe and returns all responding peers (for CLI diagnostics).
    public func probeOnce(waitSeconds: Double = 0.4) async -> [PeerMessage] {
        queue.sync {
            peers.removeAll()
            if sockFD < 0 { openSocketLocked() }
            sendLocked(kind: .probe, idleOverride: nil, peakOverride: nil, verifyingOverride: nil)
        }
        try? await Task.sleep(nanoseconds: UInt64(max(0.05, waitSeconds) * 1_000_000_000))
        return queue.sync {
            let now = CFAbsoluteTimeGetCurrent()
            pruneStaleLocked(now: now)
            return peers.values.map(\.message).sorted { $0.deviceID < $1.deviceID }
        }
    }

    private func currentDecision(
        myIdle: Double,
        myPeakDb: Float,
        activeWindowSeconds: Double,
        isDormantProbe: Bool
    ) -> PeerDecision {
        queue.sync {
            let now = CFAbsoluteTimeGetCurrent()
            pruneStaleLocked(now: now)
            return PeerElection.decide(
                myID: deviceID,
                myIdle: myIdle,
                myPeakDb: myPeakDb,
                activeWindowSeconds: activeWindowSeconds,
                isDormantProbe: isDormantProbe,
                peers: Array(peers.values),
                now: now
            )
        }
    }

    private func waitForNextPacket(timeoutSeconds: Double) async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            let id = UUID()
            let lock = NSLock()
            var resumed = false
            let resumeOnce: () -> Void = {
                lock.lock()
                if resumed {
                    lock.unlock()
                    return
                }
                resumed = true
                lock.unlock()
                cont.resume()
            }
            let timer = DispatchWorkItem { [weak self] in
                self?.removeWaiterLocked(id: id)
                resumeOnce()
            }
            let onPacket: () -> Void = {
                timer.cancel()
                resumeOnce()
            }
            self.queue.async { [weak self] in
                self?.waiters.append((id, onPacket))
            }
            self.queue.asyncAfter(deadline: .now() + max(0.005, timeoutSeconds), execute: timer)
        }
    }

    private func removeWaiterLocked(id: UUID) {
        waiters.removeAll { $0.0 == id }
    }

    private func notifyWaitersLocked() {
        let list = waiters
        waiters.removeAll()
        for (_, cb) in list { cb() }
    }

    private func pruneStaleLocked(now: Double) {
        peers = peers.filter { now - $0.value.receivedAt <= 10.0 }
    }

    // MARK: - POSIX UDP socket (multicast + private-LAN broadcast)

    private func openSocketLocked() {
        guard envelope != nil else { return }
        guard sockFD < 0 else { return }
        let fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else { return }

        var yes: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &yes, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &yes, socklen_t(MemoryLayout<Int32>.size))

        var noLoop: UInt8 = 0
        var ttl: UInt8 = 1
        _ = setsockopt(fd, IPPROTO_IP, IP_MULTICAST_LOOP, &noLoop, socklen_t(MemoryLayout<UInt8>.size))
        _ = setsockopt(fd, IPPROTO_IP, IP_MULTICAST_TTL, &ttl, socklen_t(MemoryLayout<UInt8>.size))

        let flags = fcntl(fd, F_GETFL, 0)
        if flags >= 0 {
            _ = fcntl(fd, F_SETFL, flags | O_NONBLOCK)
        }

        var bindAddr = sockaddr_in()
        bindAddr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        bindAddr.sin_family = sa_family_t(AF_INET)
        bindAddr.sin_port = bindPort.bigEndian
        bindAddr.sin_addr = in_addr(s_addr: INADDR_ANY.bigEndian)

        let bindOK = withUnsafePointer(to: &bindAddr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
            }
        }
        guard bindOK else {
            close(fd)
            return
        }

        if bindPort != 0 {
            joinMulticastLocked(fd: fd)
        }
        sockFD = fd

        let src = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        src.setEventHandler { [weak self] in
            self?.drainIncomingLocked()
        }
        src.setCancelHandler {
            close(fd)
        }
        readSource = src
        src.resume()
    }

    private func closeSocketLocked() {
        if let src = readSource {
            readSource = nil
            sockFD = -1
            src.cancel() // closes fd in cancel handler
        } else if sockFD >= 0 {
            close(sockFD)
            sockFD = -1
        }
    }

    private func joinMulticastLocked(fd: Int32) {
        var groupAddr = in_addr()
        guard inet_pton(AF_INET, Self.multicastGroup, &groupAddr) == 1 else { return }

        var ifAddrs = [in_addr(s_addr: INADDR_ANY.bigEndian)]
        for (addr, _) in Self.privateLANInterfaces() {
            if !ifAddrs.contains(where: { $0.s_addr == addr.s_addr }) {
                ifAddrs.append(addr)
            }
        }
        for iface in ifAddrs {
            var mreq = ip_mreq(imr_multiaddr: groupAddr, imr_interface: iface)
            _ = setsockopt(fd, IPPROTO_IP, IP_ADD_MEMBERSHIP, &mreq, socklen_t(MemoryLayout<ip_mreq>.size))
        }
    }

    private func sendLocked(
        kind: PeerMessageKind,
        idleOverride: Double?,
        peakOverride: Float?,
        verifyingOverride: Bool?,
        unicastTo: sockaddr_in? = nil
    ) {
        if sockFD < 0 {
            openSocketLocked()
            guard sockFD >= 0 else { return }
        }
        let st = statusProvider?()
        let rawIdle = idleOverride ?? st?.idleSeconds ?? SystemIdle.secondsSinceLastInput() ?? 999_999
        let safeIdle = (rawIdle.isFinite && rawIdle >= 0) ? rawIdle : 999_999
        let rawPeak = peakOverride ?? st?.peakRmsDb ?? -90
        let safePeak: Float = rawPeak.isFinite ? rawPeak : -90

        seq &+= 1
        let msg = PeerMessage(
            kind: kind,
            deviceID: deviceID,
            seq: seq,
            idleSeconds: safeIdle,
            peakRmsDb: safePeak,
            displayAvailable: st?.displayAvailable ?? false,
            skydiveListening: st?.skydiveListening ?? false,
            recentlyClaimed: (kind == .claim) || (st?.recentlyClaimed ?? false) || (CFAbsoluteTimeGetCurrent() - lastClaimSentAt <= 6.0),
            currentlyVerifying: verifyingOverride ?? st?.currentlyVerifying ?? false
        )
        guard let body = try? encoder.encode(msg) else { return }
        guard let packet = envelope?.seal(body, now: UInt64(Date().timeIntervalSince1970)) else { return }
        guard packet.count <= Self.maxPacketBytes else { return }

        if let dest = unicastTo {
            sendPacketLocked(packet, to: dest)
            return
        }

        // Send to multicast group AND each private-LAN interface's directed broadcast.
        var mcast = sockaddr_in()
        mcast.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        mcast.sin_family = sa_family_t(AF_INET)
        mcast.sin_port = Self.port.bigEndian
        if inet_pton(AF_INET, Self.multicastGroup, &mcast.sin_addr) == 1 {
            sendPacketLocked(packet, to: mcast)
        }
        var sentBcast = Set<UInt32>()
        for (_, bcast) in Self.privateLANInterfaces() {
            guard sentBcast.insert(bcast.s_addr).inserted else { continue }
            var dst = sockaddr_in()
            dst.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            dst.sin_family = sa_family_t(AF_INET)
            dst.sin_port = Self.port.bigEndian
            dst.sin_addr = bcast
            sendPacketLocked(packet, to: dst)
        }
    }

    private func sendPacketLocked(_ packet: Data, to addr: sockaddr_in) {
        var copy = addr
        packet.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            withUnsafePointer(to: &copy) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    _ = sendto(sockFD, base, packet.count, 0, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
        }
    }

    private func drainIncomingLocked() {
        guard sockFD >= 0 else { return }
        var buf = [UInt8](repeating: 0, count: Self.maxPacketBytes + 1)
        while true {
            var srcAddr = sockaddr_in()
            var srcLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let n = withUnsafeMutablePointer(to: &srcAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                    recvfrom(sockFD, &buf, buf.count, 0, sa, &srcLen)
                }
            }
            if n <= 0 { break }
            guard n > 44, n <= Self.maxPacketBytes else { continue }
            guard Self.isPrivateIPv4(srcAddr.sin_addr) else { continue }

            let data = Data(bytes: buf, count: n)
            guard let body = envelope?.open(data, now: UInt64(Date().timeIntervalSince1970)),
                  let msg = try? decoder.decode(PeerMessage.self, from: body) else { continue }
            guard msg.v == PeerMessage.protocolVersion,
                  !msg.deviceID.isEmpty,
                  msg.deviceID != deviceID,
                  msg.idleSeconds.isFinite, msg.idleSeconds >= 0,
                  msg.peakRmsDb.isFinite else { continue }

            // Deduplicate repeated broadcasts across Wi-Fi + Ethernet interfaces.
            if let prevSeq = lastSeqByPeer[msg.deviceID], prevSeq == msg.seq {
                continue
            }
            lastSeqByPeer[msg.deviceID] = msg.seq

            let now = CFAbsoluteTimeGetCurrent()
            let existing = peers[msg.deviceID]
            let existingFreshClaim = existing != nil && (now - existing!.receivedAt <= 5.0) && existing!.message.kind == .claim
            if msg.kind == .probe {
                if !existingFreshClaim {
                    peers[msg.deviceID] = PeerSnapshot(message: msg, receivedAt: now)
                }
                if bindPort != 0 {
                    sendLocked(kind: .status, idleOverride: nil, peakOverride: nil, verifyingOverride: nil, unicastTo: srcAddr)
                }
                notifyWaitersLocked()
            } else if msg.kind == .status && existingFreshClaim && !msg.recentlyClaimed && !msg.skydiveListening {
                // Keep fresh claim instead of letting a slightly reordered status overwrite it.
                notifyWaitersLocked()
            } else {
                peers[msg.deviceID] = PeerSnapshot(message: msg, receivedAt: now)
                notifyWaitersLocked()
            }
        }
    }

    private static func isPrivateIPv4(_ addr: in_addr) -> Bool {
        let ip = UInt32(bigEndian: addr.s_addr)
        let a = (ip >> 24) & 0xFF
        let b = (ip >> 16) & 0xFF
        if a == 10 { return true }
        if a == 172 && (16...31).contains(b) { return true }
        if a == 192 && b == 168 { return true }
        if a == 169 && b == 254 { return true }
        return false
    }

    private static func privateLANInterfaces() -> [(in_addr, in_addr)] {
        var out: [(in_addr, in_addr)] = []
        var ifap: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifap) == 0, let first = ifap else { return out }
        defer { freeifaddrs(first) }
        var cur: UnsafeMutablePointer<ifaddrs>? = first
        while let p = cur {
            cur = p.pointee.ifa_next
            let flags = Int32(p.pointee.ifa_flags)
            guard (flags & IFF_UP) != 0,
                  (flags & IFF_RUNNING) != 0,
                  (flags & IFF_LOOPBACK) == 0,
                  (flags & IFF_POINTOPOINT) == 0,
                  let sa = p.pointee.ifa_addr,
                  sa.pointee.sa_family == UInt8(AF_INET) else { continue }
            let sin = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
            guard isPrivateIPv4(sin.sin_addr) else { continue }
            if (flags & IFF_BROADCAST) != 0,
               let dst = p.pointee.ifa_dstaddr,
               dst.pointee.sa_family == UInt8(AF_INET) {
                let bsin = dst.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                out.append((sin.sin_addr, bsin.sin_addr))
            }
        }
        return out
    }
}
