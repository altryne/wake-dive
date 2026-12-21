import AppKit
import CoreGraphics
import Foundation

public enum DisplayPauseReason: String, Equatable {
    case displayOff
    case screenLocked
    case inactiveSession
}

public struct DisplayState: Equatable {
    public let activeDisplayCount: Int
    public let onlineDisplayCount: Int
    public let screensAsleep: Bool
    public let screenLocked: Bool
    public let sessionOnConsole: Bool

    public init(
        activeDisplayCount: Int,
        onlineDisplayCount: Int,
        screensAsleep: Bool,
        screenLocked: Bool,
        sessionOnConsole: Bool
    ) {
        self.activeDisplayCount = activeDisplayCount
        self.onlineDisplayCount = onlineDisplayCount
        self.screensAsleep = screensAsleep
        self.screenLocked = screenLocked
        self.sessionOnConsole = sessionOnConsole
    }

    public var pauseReason: DisplayPauseReason? {
        if !sessionOnConsole { return .inactiveSession }
        if screenLocked { return .screenLocked }
        if screensAsleep || activeDisplayCount == 0 { return .displayOff }
        return nil
    }

    public var isDisplayAvailable: Bool {
        pauseReason == nil
    }

    public var summary: String {
        let status = pauseReason?.rawValue ?? "available"
        return "\(status) (active=\(activeDisplayCount), online=\(onlineDisplayCount), asleep=\(screensAsleep), locked=\(screenLocked), onConsole=\(sessionOnConsole))"
    }
}

private func displayReconfigurationCallback(
    _ display: CGDirectDisplayID,
    _ flags: CGDisplayChangeSummaryFlags,
    _ userInfo: UnsafeMutableRawPointer?
) {
    guard !flags.contains(.beginConfigurationFlag), let userInfo else { return }
    let monitor = Unmanaged<DisplayMonitor>.fromOpaque(userInfo).takeUnretainedValue()
    DispatchQueue.main.async {
        monitor.handleDisplayReconfiguration()
    }
}

/// Zero-polling, event-driven display & lock-screen monitor.
/// Tracks display sleep/wake, screen lock/unlock, Fast User Switching, and
/// monitor hotplug/power-off via CoreGraphics & workspace notifications.
/// Must be started and stopped on the main thread.
public final class DisplayMonitor {
    private var started = false
    private var workspaceObservers: [NSObjectProtocol] = []
    private var distributedObservers: [NSObjectProtocol] = []
    private var defaultObservers: [NSObjectProtocol] = []
    private var pendingRefresh: DispatchWorkItem?

    // Hints bridge the brief window where a notification fires before CoreGraphics/CGSession updates.
    private var screensAsleepHint: Bool?
    private var screenLockedHint: Bool?
    private var sessionOnConsoleHint: Bool?

    public private(set) var currentState: DisplayState
    public var onChange: ((DisplayState) -> Void)?

    public init() {
        self.currentState = Self.snapshot()
    }

    deinit {
        stop()
    }

    public func start() {
        guard !started else { return }
        started = true

        let wsnc = NSWorkspace.shared.notificationCenter
        workspaceObservers.append(
            wsnc.addObserver(forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in
                self?.screensAsleepHint = true
                self?.refresh(forceEmit: false)
            }
        )
        workspaceObservers.append(
            wsnc.addObserver(forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main) { [weak self] _ in
                self?.screensAsleepHint = false
                self?.screenLockedHint = nil
                self?.refresh(forceEmit: false)
                self?.scheduleRefresh(delay: 0.35)
            }
        )
        workspaceObservers.append(
            wsnc.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
                self?.screensAsleepHint = nil
                self?.screenLockedHint = nil
                self?.sessionOnConsoleHint = nil
                self?.scheduleRefresh(delay: 0.4)
            }
        )
        workspaceObservers.append(
            wsnc.addObserver(forName: NSWorkspace.sessionDidResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
                self?.sessionOnConsoleHint = false
                self?.refresh(forceEmit: false)
            }
        )
        workspaceObservers.append(
            wsnc.addObserver(forName: NSWorkspace.sessionDidBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
                self?.sessionOnConsoleHint = true
                self?.screensAsleepHint = nil
                self?.refresh(forceEmit: false)
            }
        )

        let dnc = DistributedNotificationCenter.default()
        distributedObservers.append(
            dnc.addObserver(forName: NSNotification.Name("com.apple.screenIsLocked"), object: nil, queue: .main) { [weak self] _ in
                self?.screenLockedHint = true
                self?.refresh(forceEmit: false)
            }
        )
        distributedObservers.append(
            dnc.addObserver(forName: NSNotification.Name("com.apple.screenIsUnlocked"), object: nil, queue: .main) { [weak self] _ in
                self?.screenLockedHint = false
                self?.screensAsleepHint = nil
                self?.refresh(forceEmit: false)
                self?.scheduleRefresh(delay: 0.4)
            }
        )

        defaultObservers.append(
            NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification,
                object: nil,
                queue: .main
            ) { [weak self] _ in
                self?.handleDisplayReconfiguration()
            }
        )

        CGDisplayRegisterReconfigurationCallback(
            displayReconfigurationCallback,
            Unmanaged.passUnretained(self).toOpaque()
        )

        currentState = Self.snapshot()
        WakeDiveLog.write("Display state: \(currentState.summary)")
    }

    public func stop() {
        guard started else { return }
        started = false
        pendingRefresh?.cancel()
        pendingRefresh = nil
        CGDisplayRemoveReconfigurationCallback(
            displayReconfigurationCallback,
            Unmanaged.passUnretained(self).toOpaque()
        )
        let wsnc = NSWorkspace.shared.notificationCenter
        for o in workspaceObservers { wsnc.removeObserver(o) }
        workspaceObservers.removeAll()
        let dnc = DistributedNotificationCenter.default()
        for o in distributedObservers { dnc.removeObserver(o) }
        distributedObservers.removeAll()
        for o in defaultObservers { NotificationCenter.default.removeObserver(o) }
        defaultObservers.removeAll()
    }

    fileprivate func handleDisplayReconfiguration() {
        guard started else { return }
        // Clear stale sleep hint on real display topology transitions (e.g. monitor turned on/off or KVM switch).
        screensAsleepHint = nil
        scheduleRefresh(delay: 0.15)
    }

    private func scheduleRefresh(delay: Double) {
        pendingRefresh?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.refresh(forceEmit: false)
        }
        pendingRefresh = work
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0.02, delay), execute: work)
    }

    @discardableResult
    public func refresh(forceEmit: Bool = false) -> DisplayState {
        let next = Self.snapshot(
            screensAsleepHint: screensAsleepHint,
            screenLockedHint: screenLockedHint,
            sessionOnConsoleHint: sessionOnConsoleHint
        )
        let changed = next != currentState
        currentState = next
        if forceEmit || changed {
            onChange?(next)
        }
        return next
    }

    public static func snapshot(
        screensAsleepHint: Bool? = nil,
        screenLockedHint: Bool? = nil,
        sessionOnConsoleHint: Bool? = nil
    ) -> DisplayState {
        var onlineBuf = [CGDirectDisplayID](repeating: 0, count: 32)
        var onlineCount: UInt32 = 0
        CGGetOnlineDisplayList(32, &onlineBuf, &onlineCount)
        let onlineIDs = onlineBuf.prefix(Int(onlineCount))

        var onlineAwake = 0
        var activeAwake = 0
        for id in onlineIDs {
            if CGDisplayIsAsleep(id) == 0 {
                onlineAwake += 1
                if CGDisplayIsActive(id) != 0 {
                    activeAwake += 1
                }
            }
        }

        let hardwareAsleep = onlineCount > 0 && onlineAwake == 0
        let screensAsleep = (screensAsleepHint == true) || hardwareAsleep

        var sessionLocked = false
        var sessionOnConsole = true
        if let dict = CGSessionCopyCurrentDictionary() as? [String: Any] {
            if let locked = dict["CGSSessionScreenIsLocked"] as? Bool {
                sessionLocked = locked
            } else if let lockedNum = dict["CGSSessionScreenIsLocked"] as? NSNumber {
                sessionLocked = lockedNum.boolValue
            }
            if let onConsole = dict["kCGSSessionOnConsoleKey"] as? Bool {
                sessionOnConsole = onConsole
            } else if let onConsoleNum = dict["kCGSSessionOnConsoleKey"] as? NSNumber {
                sessionOnConsole = onConsoleNum.boolValue
            }
        }

        // Prefer explicit notification hints over momentary lag in CGSession, while honoring live locked=true on launch.
        let locked = screenLockedHint ?? sessionLocked
        let onConsole = sessionOnConsoleHint ?? sessionOnConsole

        return DisplayState(
            activeDisplayCount: activeAwake,
            onlineDisplayCount: Int(onlineCount),
            screensAsleep: screensAsleep,
            screenLocked: locked,
            sessionOnConsole: onConsole
        )
    }
}
