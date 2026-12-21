import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

public enum TriggerOutcome: Equatable {
    case alreadyListening
    case triggeredVoiceConfirmed
    case triggeredVoiceToggledConfirmed
    case triggeredUnconfirmed
    case launchedCustomAction
    case needsAccessibilityPermission
    case failed(String)

    public var summary: String {
        switch self {
        case .alreadyListening: return "Skydive already listening"
        case .triggeredVoiceConfirmed: return "Skydive opened in voice mode"
        case .triggeredVoiceToggledConfirmed: return "Skydive switched to voice mode"
        case .triggeredUnconfirmed: return "Sent wake hotkey (voice mic not confirmed)"
        case .launchedCustomAction: return "Custom action executed"
        case .needsAccessibilityPermission: return "Grant Accessibility permission in System Settings"
        case .failed(let msg): return "Trigger failed: \(msg)"
        }
    }
}

public struct SkydiveWindowInfo: Equatable {
    public let windowID: Int
    public let layer: Int
    public let alpha: Double
    public let width: Double
    public let height: Double
    public let x: Double
    public let y: Double

    public var description: String {
        String(format: "#%d layer=%d alpha=%.2f %.0fx%.0f@(%.0f,%.0f)", windowID, layer, alpha, width, height, x, y)
    }
}

public enum SkydiveTrigger {
    public static let skydiveBundleID = "com.openai.sky.dive"

    public static func isAccessibilityTrusted(prompt: Bool = false) -> Bool {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        return AXIsProcessTrustedWithOptions([key: prompt] as CFDictionary)
    }

    public static func openAccessibilitySettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
    }

    public static func openMicrophoneSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
            NSWorkspace.shared.open(url)
        }
    }

    public static func openSpeechRecognitionSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_SpeechRecognition") {
            NSWorkspace.shared.open(url)
        }
    }

    public static func runningSkydiveApp() -> NSRunningApplication? {
        NSRunningApplication.runningApplications(withBundleIdentifier: skydiveBundleID).first
    }

    public static func readLauncherInput() -> String? {
        CFPreferencesAppSynchronize(skydiveBundleID as CFString)
        return CFPreferencesCopyAppValue("skydive.launcherInput" as CFString, skydiveBundleID as CFString) as? String
    }

    /// Returns on-screen, non-trivial compositor windows owned by Skydive.
    /// Zero permissions required.
    public static func visibleWindows(pid: pid_t) -> [SkydiveWindowInfo] {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        var out: [SkydiveWindowInfo] = []
        for w in list {
            guard let ownerPID = w[kCGWindowOwnerPID as String] as? pid_t, ownerPID == pid else { continue }
            let alpha = w[kCGWindowAlpha as String] as? Double ?? 0
            let layer = w[kCGWindowLayer as String] as? Int ?? 0
            let bounds = w[kCGWindowBounds as String] as? [String: Any] ?? [:]
            let width = bounds["Width"] as? Double ?? 0
            let height = bounds["Height"] as? Double ?? 0
            let x = bounds["X"] as? Double ?? 0
            let y = bounds["Y"] as? Double ?? 0
            if alpha > 0.05 && width >= 120 && height >= 40 {
                let wid = w[kCGWindowNumber as String] as? Int ?? 0
                out.append(SkydiveWindowInfo(windowID: wid, layer: layer, alpha: alpha, width: width, height: height, x: x, y: y))
            }
        }
        return out
    }

    public static func execute(
        config: WakeDiveConfig,
        releaseMic: @escaping () async -> Void
    ) async -> TriggerOutcome {
        if config.playTriggerChime {
            await MainActor.run {
                _ = NSSound(named: NSSound.Name("Pop"))?.play()
            }
        }

        switch config.triggerMode {
        case .appleShortcut:
            let name = config.appleShortcutName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return .failed("Apple Shortcut name is empty") }
            await releaseMic()
            return await runProcess("/usr/bin/shortcuts", args: ["run", name])

        case .shellCommand:
            let cmd = config.shellCommand.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cmd.isEmpty else { return .failed("Shell command is empty") }
            await releaseMic()
            return await runProcess("/bin/zsh", args: ["-lc", cmd])

        case .skydiveShortcut:
            if CoreAudioMonitor.isSkydiveListening() {
                WakeDiveLog.write("Trigger skipped: Skydive is already actively listening")
                return .alreadyListening
            }
            guard isAccessibilityTrusted(prompt: false) else {
                WakeDiveLog.write("Trigger blocked: Accessibility permission not granted")
                return .needsAccessibilityPermission
            }

            // Release our mic before launching/waking Skydive so its audio opens without contention.
            await releaseMic()
            try? await Task.sleep(nanoseconds: 80_000_000)

            // Ensure Skydive.app is running.
            // IMPORTANT: Do NOT blindly send ⌃Space right after a cold launch!
            // Cold-launching Skydive.app already opens its launcher window (even when Codex/ChatGPT
            // is closed). Sending ⌃Space while Skydive is still booting causes SkydiveHelper to queue
            // an (aevt,rapp) reopen event that toggles the brand-new window closed and exits Skydive
            // with status 0 (~14 ms after receiving rapp).
            var skydiveApp = runningSkydiveApp()
            var didColdLaunch = false
            if skydiveApp == nil {
                WakeDiveLog.write("Skydive.app not running; launching...")
                if await launchSkydiveApp() {
                    didColdLaunch = true
                    skydiveApp = await waitForRunningSkydive(timeoutSeconds: 5.0)
                }
            }

            let launcherInput = readLauncherInput() ?? "unknown"
            let prevFront = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown"
            let initialWindows = skydiveApp.map { visibleWindows(pid: $0.processIdentifier) } ?? []
            let wasVisible = !initialWindows.isEmpty
            WakeDiveLog.write("Trigger start: launcherInput=\(launcherInput) wasVisible=\(wasVisible) coldLaunch=\(didColdLaunch) windows=[\(initialWindows.map(\.description).joined(separator: ", "))] front=\(prevFront)")

            if wasVisible, let app = skydiveApp {
                // Skydive's overlay is already on screen (likely typing mode or disconnected).
                // Do NOT press Control+Space first (that would minimize it); switch directly to voice.
                if config.ensureVoiceMode {
                    if await ensureVoiceOnVisibleSkydive(app: app, config: config) {
                        return .triggeredVoiceToggledConfirmed
                    }
                }
                // Still not listening — re-check AX voice UI before cycling the hotkey so we never
                // dismiss an already-connecting voice overlay.
                if let reason = await waitForVoiceActive(pid: app.processIdentifier, timeoutSeconds: 0.1) {
                    WakeDiveLog.write("Skydive voice active before hotkey cycle (\(reason))")
                    return .triggeredVoiceConfirmed
                }
                WakeDiveLog.write("Visible Skydive did not enter voice mode; cycling open shortcut \(config.openSkydiveShortcut.displayString)")
                await postKeyComboGlobally(config.openSkydiveShortcut)
                try? await Task.sleep(nanoseconds: 350_000_000)
                if let reason = await waitForVoiceActive(pid: app.processIdentifier, timeoutSeconds: 0.15) {
                    WakeDiveLog.write("Skydive voice confirmed after open shortcut (\(reason))")
                    return .triggeredVoiceConfirmed
                }
                if visibleWindows(pid: app.processIdentifier).isEmpty {
                    await postKeyComboGlobally(config.openSkydiveShortcut)
                    return await awaitOpenAndEnsureVoice(app: app, config: config, launcherInput: launcherInput, windowTimeoutSeconds: 1.8)
                }
                logUnconfirmedState(pid: app.processIdentifier)
                return .triggeredUnconfirmed
            }

            if didColdLaunch, let app = skydiveApp {
                // Wait for the cold-launched Skydive window to finish appearing before deciding
                // whether a hotkey is needed (avoids duplicate rapp toggling it closed).
                let coldAppeared = await waitForWindowOrExit(app: app, timeoutSeconds: 5.0)
                if coldAppeared {
                    WakeDiveLog.write("Cold-launched Skydive appeared without sending \(config.openSkydiveShortcut.displayString)")
                    return await awaitOpenAndEnsureVoice(app: app, config: config, launcherInput: launcherInput, windowTimeoutSeconds: 0.5)
                }
                if app.isTerminated {
                    WakeDiveLog.write("Cold-launched Skydive exited before showing a window; sending \(config.openSkydiveShortcut.displayString) once via SkydiveHelper")
                } else {
                    WakeDiveLog.write("Cold-launched Skydive stayed hidden after 5.0s; sending \(config.openSkydiveShortcut.displayString)")
                }
                await postKeyComboGlobally(config.openSkydiveShortcut)
                guard let liveApp = await waitForRunningSkydive(timeoutSeconds: 2.5) else {
                    return .triggeredUnconfirmed
                }
                return await awaitOpenAndEnsureVoice(app: liveApp, config: config, launcherInput: launcherInput, windowTimeoutSeconds: 3.0)
            }

            // Skydive is already running in the background (hidden/minimized) — or couldn't be
            // launched directly (let SkydiveHelper handle the shortcut): send its global open hotkey.
            if Self.shouldSendInitialOpenHotkey(wasVisible: wasVisible, didColdLaunch: didColdLaunch) {
                await postKeyComboGlobally(config.openSkydiveShortcut)
            }
            let resolvedApp: NSRunningApplication?
            if let existing = skydiveApp {
                resolvedApp = existing
            } else {
                resolvedApp = await waitForRunningSkydive(timeoutSeconds: 2.5)
            }
            guard let app = resolvedApp else {
                return .triggeredUnconfirmed
            }
            return await awaitOpenAndEnsureVoice(app: app, config: config, launcherInput: launcherInput, windowTimeoutSeconds: skydiveApp == nil ? 3.5 : 1.8)
        }
    }

    private static func waitForRunningSkydive(timeoutSeconds: Double) async -> NSRunningApplication? {
        let stepNs: UInt64 = 100_000_000
        let totalNs = UInt64(max(0.1, timeoutSeconds) * 1_000_000_000)
        var elapsed: UInt64 = 0
        while elapsed <= totalNs {
            if let app = runningSkydiveApp(), !app.isTerminated {
                return app
            }
            if elapsed >= totalNs { break }
            try? await Task.sleep(nanoseconds: stepNs)
            elapsed += stepNs
        }
        return nil
    }

    /// Cold-launching `Skydive.app` already opens its overlay; sending `⌃Space` immediately
    /// causes `SkydiveHelper` to queue an `(aevt,rapp)` that toggles it closed and exits it.
    public static func shouldSendInitialOpenHotkey(wasVisible: Bool, didColdLaunch: Bool) -> Bool {
        !wasVisible && !didColdLaunch
    }

    private static func waitForWindowOrExit(app: NSRunningApplication, timeoutSeconds: Double) async -> Bool {
        let pid = app.processIdentifier
        let stepNs: UInt64 = 100_000_000
        let totalNs = UInt64(max(0.2, timeoutSeconds) * 1_000_000_000)
        var elapsed: UInt64 = 0
        while elapsed < totalNs {
            if app.isTerminated { return false }
            if CoreAudioMonitor.isSkydiveListening() || !visibleWindows(pid: pid).isEmpty {
                return true
            }
            try? await Task.sleep(nanoseconds: stepNs)
            elapsed += stepNs
        }
        return !app.isTerminated && (CoreAudioMonitor.isSkydiveListening() || !visibleWindows(pid: pid).isEmpty)
    }

    private static func awaitOpenAndEnsureVoice(
        app: NSRunningApplication,
        config: WakeDiveConfig,
        launcherInput: String,
        windowTimeoutSeconds: Double = 1.8
    ) async -> TriggerOutcome {
        let pid = app.processIdentifier
        guard config.ensureVoiceMode else {
            return .triggeredUnconfirmed
        }

        // Wait for either Skydive's mic or visible window to appear (stop early if it exits).
        let appeared = await waitForWindowOrExit(app: app, timeoutSeconds: windowTimeoutSeconds)
        if CoreAudioMonitor.isSkydiveListening() {
            return .triggeredVoiceConfirmed
        }
        guard appeared else {
            // Skydive never appeared — NEVER send Command+D (would bookmark the browser!).
            WakeDiveLog.write("Skydive window did not appear after \(config.openSkydiveShortcut.displayString); skipping voice toggle to avoid sending keys to other apps")
            logUnconfirmedState(pid: pid)
            return .triggeredUnconfirmed
        }

        // Re-read launcherInput in case it changed, and give LiveKitWebRTC headroom when already in voice mode
        // so we don't prematurely toggle it back to typing.
        let currentInput = readLauncherInput() ?? launcherInput
        let initialWait = (currentInput == "typing") ? 0.45 : max(2.2, config.voiceVerifyTimeoutSeconds)
        if currentInput != "typing" {
            // Poll both CoreAudio mic (when skydive.nativeMic=1) and AX voice UI (when Skydive
            // routes audio via ScreenCaptureKit/replayd with nativeMic=0).
            if let reason = await waitForVoiceActive(pid: pid, timeoutSeconds: initialWait) {
                WakeDiveLog.write("Skydive voice confirmed active (\(reason))")
                return .triggeredVoiceConfirmed
            }
        } else if let reason = await waitForVoiceActive(pid: pid, timeoutSeconds: initialWait) {
            WakeDiveLog.write("Skydive voice confirmed active (\(reason))")
            return .triggeredVoiceConfirmed
        }

        // Window is visible, mic is still off -> switch to voice mode strictly on Skydive (never global!).
        if await ensureVoiceOnVisibleSkydive(app: app, config: config) {
            return .triggeredVoiceToggledConfirmed
        }

        logUnconfirmedState(pid: pid)
        return .triggeredUnconfirmed
    }

    /// Switches a visible Skydive window into voice mode without ever leaking `⌘D` to another app.
    /// 1. Tries pressing Skydive's own Voice/Microphone button via Accessibility (AXUIElement).
    /// 2. Falls back to targeting `voiceToggleShortcut` (default ⌘D) strictly via `CGEvent.postToPid(pid)`
    ///    after verifying Skydive is still visible on screen (never `.cghidEventTap`).
    private static func ensureVoiceOnVisibleSkydive(app: NSRunningApplication, config: WakeDiveConfig) async -> Bool {
        let pid = app.processIdentifier
        guard !visibleWindows(pid: pid).isEmpty else { return false }

        let buttons = inspectAXButtons(pid: pid)
        if !buttons.isEmpty {
            WakeDiveLog.write("Skydive AX buttons: \(buttons.map(\.summary).prefix(16).joined(separator: "; "))")
        }
        if Self.isVoiceUIAlreadyActive(buttonSummaries: buttons.map(\.summary)) {
            WakeDiveLog.write("Skydive voice UI already active; skipping button press and ⌘D")
            return true
        }

        if let pressedLabel = tryPressVoiceButtonAX(buttons: buttons) {
            WakeDiveLog.write("Pressed Skydive AX voice button: \(pressedLabel)")
            // Poll continuously for BOTH mic and AX voice UI (e.g. "Expand voice input" /
            // "Cancel voice connection"), since skydive.nativeMic=0 routes audio via replayd
            // and never appears under com.openai.sky.dive in CoreAudio.
            if let reason = await waitForVoiceActive(pid: pid, timeoutSeconds: 2.2) {
                WakeDiveLog.write("Skydive voice confirmed after pressing \(pressedLabel) (\(reason))")
                return true
            }
            // If the dormant voice button is still present and Skydive wasn't frontmost,
            // briefly activate Skydive and press once more (some SwiftUI pills ignore unfocused AXPress).
            let midButtons = inspectAXButtons(pid: pid)
            if !midButtons.isEmpty {
                WakeDiveLog.write("Skydive AX buttons after press: \(midButtons.map(\.summary).prefix(16).joined(separator: "; "))")
            }
            if NSWorkspace.shared.frontmostApplication?.processIdentifier != pid,
               Self.hasDormantVoicePrompt(buttonSummaries: midButtons.map(\.summary)) {
                await MainActor.run { _ = app.activate() }
                _ = await waitUntil(timeoutSeconds: 0.25) {
                    NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
                }
                if let retryLabel = tryPressVoiceButtonAX(buttons: midButtons) {
                    WakeDiveLog.write("Retried AX voice button after activating Skydive: \(retryLabel)")
                    if let reason = await waitForVoiceActive(pid: pid, timeoutSeconds: 2.2) {
                        WakeDiveLog.write("Skydive voice confirmed after activated retry (\(reason))")
                        return true
                    }
                }
            }
        }

        // Re-check Skydive is still visible and NOT already in voice mode before sending ⌘D
        // (sending ⌘D while voice is already connecting/active flips launcherInput to voiceWithEditor).
        guard !visibleWindows(pid: pid).isEmpty else { return false }
        let preToggleButtons = inspectAXButtons(pid: pid)
        if Self.isVoiceUIAlreadyActive(buttonSummaries: preToggleButtons.map(\.summary)) || CoreAudioMonitor.isSkydiveListening() {
            WakeDiveLog.write("Skydive voice became active before ⌘D fallback; skipping shortcut")
            return true
        }

        // Briefly activate Skydive so its key-window responder handles the PID-targeted shortcut,
        // while still posting ONLY to `pid` (cannot trigger browser ⌘D bookmark!).
        let frontBefore = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown"
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != pid {
            await MainActor.run {
                _ = app.activate()
            }
            _ = await waitUntil(timeoutSeconds: 0.30) {
                NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
            }
        }
        let frontNow = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown"
        WakeDiveLog.write("Sending PID-targeted \(config.voiceToggleShortcut.displayString) to Skydive pid=\(pid) (front \(frontBefore) -> \(frontNow))")
        await postKeyCombo(config.voiceToggleShortcut, toPID: pid)

        if let reason = await waitForVoiceActive(pid: pid, timeoutSeconds: max(2.2, config.voiceVerifyTimeoutSeconds)) {
            WakeDiveLog.write("Skydive voice confirmed after \(config.voiceToggleShortcut.displayString) (\(reason))")
            return true
        }
        return false
    }

    // MARK: - Accessibility inspection (Skydive voice button)

    public static func inspectAXButtons(pid: pid_t, maxDepth: Int = 8, maxNodes: Int = 200) -> [(element: AXUIElement, summary: String)] {
        let appEl = AXUIElementCreateApplication(pid)
        var windowsRef: CFTypeRef?
        guard AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &windowsRef) == .success,
              let windows = windowsRef as? [AXUIElement] else {
            return []
        }

        var results: [(AXUIElement, String)] = []
        var visited = 0
        var queue: [(AXUIElement, Int)] = windows.map { ($0, 0) }

        while !queue.isEmpty && visited < maxNodes {
            let (el, depth) = queue.removeFirst()
            visited += 1
            let role = axString(el, kAXRoleAttribute) ?? ""
            if role == kAXButtonRole as String || role == kAXCheckBoxRole as String || role == kAXRadioButtonRole as String || role == "AXToggle" {
                let title = axString(el, kAXTitleAttribute) ?? ""
                let desc = axString(el, kAXDescriptionAttribute) ?? ""
                let help = axString(el, kAXHelpAttribute) ?? ""
                let ident = axString(el, kAXIdentifierAttribute) ?? ""
                let joined = [title, desc, help, ident].filter { !$0.isEmpty }.joined(separator: " | ")
                if !joined.isEmpty {
                    results.append((el, "\(role): \(joined)"))
                }
            }
            if depth < maxDepth {
                var childrenRef: CFTypeRef?
                if AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &childrenRef) == .success,
                   let children = childrenRef as? [AXUIElement] {
                    for c in children {
                        queue.append((c, depth + 1))
                    }
                }
            }
        }
        return results
    }

    /// Returns true when Skydive's overlay shows a dormant or muted voice action
    /// (e.g. the disconnected "Control computer" pill with "Speak to Skydive" or "Unmute microphone").
    public static func hasDormantVoicePrompt(buttonSummaries: [String]) -> Bool {
        let lowers = buttonSummaries.map { $0.lowercased() }
        return lowers.contains {
            $0.contains("speak to skydive") ||
            $0.contains("start listening") ||
            $0.contains("unmute microphone") ||
            $0.contains("voice paused") ||
            ($0.contains("unmute") && !$0.contains("remote playback"))
        }
    }

    /// Returns true when Skydive's overlay is already showing its active or connecting voice bar
    /// without a dormant "Speak to Skydive" / "Unmute microphone" button.
    public static func isVoiceUIAlreadyActive(buttonSummaries: [String]) -> Bool {
        if hasDormantVoicePrompt(buttonSummaries: buttonSummaries) { return false }
        let lowers = buttonSummaries.map { $0.lowercased() }
        return lowers.contains {
            let s = $0.replacingOccurrences(of: "unmute", with: "enableaudio")
            return s.contains("expand voice input") ||
                s.contains("collapse voice input") ||
                s.contains("cancel voice connection") ||
                s.contains("starting voice") ||
                s.contains("mute microphone")
        }
    }

    private static func tryPressVoiceButtonAX(buttons: [(element: AXUIElement, summary: String)]) -> String? {
        let preferred = ["speak to skydive", "unmute microphone", "start listening", "unmute"]
        let positive = ["voice", "microphone", "speak", "talk", "dictat"]
        let negative = ["remote playback", "mute", "stop", "close", "dismiss", "cancel", "end", "typing", "type", "keyboard", "settings", "prefer", "more", "menu", "share", "screen", "expand", "collapse", "shrink", "minimize"]

        func isEligible(_ el: AXUIElement, _ summary: String) -> Bool {
            let lower = summary.lowercased()
            let sanitized = lower.replacingOccurrences(of: "unmute", with: "enableaudio")
            if negative.contains(where: { sanitized.contains($0) }) { return false }
            var enabledRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(el, kAXEnabledAttribute as CFString, &enabledRef) == .success,
               let enabled = enabledRef as? Bool, !enabled {
                return false
            }
            return true
        }

        for (el, summary) in buttons {
            let lower = summary.lowercased()
            if preferred.contains(where: { lower.contains($0) }) && isEligible(el, summary) {
                if AXUIElementPerformAction(el, kAXPressAction as CFString) == .success {
                    return summary
                }
            }
        }
        for (el, summary) in buttons {
            let lower = summary.lowercased()
            let isMicWord = lower.range(of: #"\bmic\b"#, options: .regularExpression) != nil
            if (isMicWord || positive.contains(where: { lower.contains($0) })) && isEligible(el, summary) {
                if AXUIElementPerformAction(el, kAXPressAction as CFString) == .success {
                    return summary
                }
            }
        }
        return nil
    }

    private static func axString(_ el: AXUIElement, _ attr: String) -> String? {
        var ref: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, attr as CFString, &ref) == .success else { return nil }
        return ref as? String
    }

    private static func logUnconfirmedState(pid: pid_t) {
        let wins = visibleWindows(pid: pid).map(\.description).joined(separator: ", ")
        let activeMic = CoreAudioMonitor.snapshotActiveInputProcesses(excludingPID: getpid()).map { "\($0.bundleID)(\($0.pid))" }.sorted().joined(separator: ", ")
        let front = NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "unknown"
        let input = readLauncherInput() ?? "unknown"
        let btns = inspectAXButtons(pid: pid, maxDepth: 12, maxNodes: 300).map(\.summary).prefix(16).joined(separator: "; ")
        WakeDiveLog.write("Unconfirmed voice state: launcherInput=\(input) front=\(front) windows=[\(wins)] activeMic=[\(activeMic)] axButtons=[\(btns)]")
    }

    // MARK: - Helpers

    private static func launchSkydiveApp() async -> Bool {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: skydiveBundleID) {
            candidates.append(url)
        }
        candidates.append(URL(fileURLWithPath: ("~/.codex/skydive/Skydive.app" as NSString).expandingTildeInPath))
        candidates.append(URL(fileURLWithPath: "/Applications/ChatGPT.app/Contents/Resources/Skydive.app"))

        guard let appURL = candidates.first(where: { fm.fileExists(atPath: $0.path) }) else {
            return false
        }
        let cfg = NSWorkspace.OpenConfiguration()
        cfg.activates = false
        cfg.addsToRecentItems = false
        do {
            _ = try await NSWorkspace.shared.openApplication(at: appURL, configuration: cfg)
            return true
        } catch {
            WakeDiveLog.write("Failed to launch Skydive.app: \(error.localizedDescription)")
            return false
        }
    }

    private static func waitForVoiceActive(pid: pid_t, timeoutSeconds: Double) async -> String? {
        let stepNs: UInt64 = 150_000_000
        let totalNs = UInt64(max(0.1, timeoutSeconds) * 1_000_000_000)
        var elapsed: UInt64 = 0
        while elapsed <= totalNs {
            if CoreAudioMonitor.isSkydiveListening() {
                return "CoreAudio mic active"
            }
            let buttons = inspectAXButtons(pid: pid)
            if Self.isVoiceUIAlreadyActive(buttonSummaries: buttons.map(\.summary)) {
                return "AX voice UI: \(buttons.map(\.summary).prefix(6).joined(separator: "; "))"
            }
            if elapsed >= totalNs { break }
            try? await Task.sleep(nanoseconds: stepNs)
            elapsed += stepNs
        }
        return nil
    }

    private static func waitUntil(timeoutSeconds: Double, condition: () -> Bool) async -> Bool {
        let stepNs: UInt64 = 100_000_000
        let totalNs = UInt64(max(0.1, timeoutSeconds) * 1_000_000_000)
        var elapsed: UInt64 = 0
        while elapsed < totalNs {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: stepNs)
            elapsed += stepNs
        }
        return condition()
    }

    public static func postKeyComboGlobally(_ combo: KeyCombo) async {
        let src = CGEventSource(stateID: .hidSystemState)
        let flags = combo.modifierFlags
        let keyDown = CGEvent(keyboardEventSource: src, virtualKey: combo.keyCode, keyDown: true)
        let keyUp = CGEvent(keyboardEventSource: src, virtualKey: combo.keyCode, keyDown: false)
        keyDown?.flags = flags
        keyUp?.flags = flags
        keyDown?.post(tap: .cghidEventTap)
        try? await Task.sleep(nanoseconds: 25_000_000)
        keyUp?.post(tap: .cghidEventTap)
    }

    public static func postKeyCombo(_ combo: KeyCombo, toPID pid: pid_t) async {
        let src = CGEventSource(stateID: .privateState)
        let flags = combo.modifierFlags
        let keyDown = CGEvent(keyboardEventSource: src, virtualKey: combo.keyCode, keyDown: true)
        let keyUp = CGEvent(keyboardEventSource: src, virtualKey: combo.keyCode, keyDown: false)
        keyDown?.flags = flags
        keyUp?.flags = flags
        keyDown?.postToPid(pid)
        try? await Task.sleep(nanoseconds: 25_000_000)
        keyUp?.postToPid(pid)
    }

    private static func runProcess(_ launchPath: String, args: [String]) async -> TriggerOutcome {
        await withCheckedContinuation { cont in
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: launchPath)
            proc.arguments = args
            proc.standardOutput = FileHandle.nullDevice
            let errPipe = Pipe()
            proc.standardError = errPipe
            proc.terminationHandler = { p in
                if p.terminationStatus == 0 {
                    cont.resume(returning: .launchedCustomAction)
                } else {
                    let data = errPipe.fileHandleForReading.readDataToEndOfFile()
                    let msg = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "exit \(p.terminationStatus)"
                    cont.resume(returning: .failed(msg))
                }
            }
            do {
                try proc.run()
            } catch {
                cont.resume(returning: .failed(error.localizedDescription))
            }
        }
    }
}
