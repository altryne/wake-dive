import CoreAudio
import Foundation

public struct AudioInputProcess: Hashable {
    public let pid: pid_t
    public let bundleID: String
}

/// Zero-polling, event-driven CoreAudio monitor using macOS 14.2+ Audio Process objects.
/// Tracks when Skydive (`com.openai.sky.dive`) or other apps are actively capturing mic input,
/// while ignoring Wake Dive itself and Apple's AOP-backed `com.apple.CoreSpeech`.
public final class CoreAudioMonitor {
    public static let skydiveBundleID = "com.openai.sky.dive"
    public static let skydiveBundleIDs: Set<String> = [
        "com.openai.sky.dive",
        "com.openai.sky.dive.agent",
    ]
    private static let ignoredBundleIDs: Set<String> = [
        "com.apple.CoreSpeech",
        "com.apple.corespeechd",
        "com.apple.accessibility.heard",
        "com.openai.codex.system-audio-spectrum",
    ]

    private let queue = DispatchQueue(label: "com.altryne.wakedive.coreaudio-monitor", qos: .utility)
    private let ownPID = getpid()
    private var observedProcesses: Set<AudioObjectID> = []
    private var listListener: AudioObjectPropertyListenerBlock?
    private var procListener: AudioObjectPropertyListenerBlock?
    private var started = false

    private var lastActive: Set<AudioInputProcess> = []
    public var onChange: ((Set<AudioInputProcess>) -> Void)?

    public init() {}

    deinit {
        stop()
    }

    public func start() {
        queue.async { [weak self] in
            self?.startLocked()
        }
    }

    public func stop() {
        queue.sync {
            stopLocked()
        }
    }

    private func startLocked() {
        guard !started else { return }
        started = true

        let listBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.refreshProcessListenersLocked()
            self?.evaluateLocked(forceEmit: false)
        }
        self.listListener = listBlock

        let procBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            self?.evaluateLocked(forceEmit: false)
        }
        self.procListener = procBlock

        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            queue,
            listBlock
        )

        refreshProcessListenersLocked()
        evaluateLocked(forceEmit: true)
    }

    private func stopLocked() {
        guard started else { return }
        started = false
        if let listListener {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwarePropertyProcessObjectList,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject),
                &addr,
                queue,
                listListener
            )
            self.listListener = nil
        }
        if let procListener {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyIsRunningInput,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            for oid in observedProcesses {
                AudioObjectRemovePropertyListenerBlock(oid, &addr, queue, procListener)
            }
            self.procListener = nil
        }
        observedProcesses.removeAll()
    }

    private func refreshProcessListenersLocked() {
        guard let procListener else { return }
        let current = Set(Self.queryProcessObjects())
        let removed = observedProcesses.subtracting(current)
        let added = current.subtracting(observedProcesses)

        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioProcessPropertyIsRunningInput,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        for oid in removed {
            AudioObjectRemovePropertyListenerBlock(oid, &addr, queue, procListener)
        }
        for oid in added {
            AudioObjectAddPropertyListenerBlock(oid, &addr, queue, procListener)
        }
        observedProcesses = current
    }

    private func evaluateLocked(forceEmit: Bool) {
        let active = Self.snapshotActiveInputProcesses(excludingPID: ownPID)
        if forceEmit || active != lastActive {
            lastActive = active
            let cb = onChange
            DispatchQueue.main.async {
                cb?(active)
            }
        }
    }

    public static func isSkydiveListening() -> Bool {
        let active = snapshotActiveInputProcesses(excludingPID: -1)
        return active.contains { skydiveBundleIDs.contains($0.bundleID) }
    }

    public static func snapshotActiveInputProcesses(excludingPID: pid_t) -> Set<AudioInputProcess> {
        var result = Set<AudioInputProcess>()
        for oid in queryProcessObjects() {
            var running: UInt32 = 0
            var rSize = UInt32(MemoryLayout<UInt32>.size)
            var rAddr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyIsRunningInput,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            guard AudioObjectGetPropertyData(oid, &rAddr, 0, nil, &rSize, &running) == noErr,
                  running != 0 else { continue }

            var pid: pid_t = 0
            var pSize = UInt32(MemoryLayout<pid_t>.size)
            var pAddr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyPID,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            guard AudioObjectGetPropertyData(oid, &pAddr, 0, nil, &pSize, &pid) == noErr,
                  pid != excludingPID else { continue }

            var cfBid: Unmanaged<CFString>?
            var bSize = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
            var bAddr = AudioObjectPropertyAddress(
                mSelector: kAudioProcessPropertyBundleID,
                mScope: kAudioObjectPropertyScopeGlobal,
                mElement: kAudioObjectPropertyElementMain
            )
            var bid = ""
            if AudioObjectGetPropertyData(oid, &bAddr, 0, nil, &bSize, &cfBid) == noErr,
               let str = cfBid?.takeRetainedValue() as String? {
                bid = str
            }
            if ignoredBundleIDs.contains(bid) || bid.hasPrefix("com.apple.siri") {
                continue
            }
            result.insert(AudioInputProcess(pid: pid, bundleID: bid.isEmpty ? "pid:\(pid)" : bid))
        }
        return result
    }

    private static func queryProcessObjects() -> [AudioObjectID] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyProcessObjectList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
              size > 0 else { return [] }
        let count = Int(size) / MemoryLayout<AudioObjectID>.size
        var list = [AudioObjectID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &list) == noErr else {
            return []
        }
        return list
    }
}
