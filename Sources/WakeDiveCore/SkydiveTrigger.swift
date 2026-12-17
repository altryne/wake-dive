import AppKit
import ApplicationServices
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
        case .triggeredVoiceToggledConfirmed: return "Skydive opened & switched to voice mode"
        case .triggeredUnconfirmed: return "Shortcut sent (voice mic not yet confirmed)"
        case .launchedCustomAction: return "Custom action executed"
        case .needsAccessibilityPermission: return "Grant Accessibility permission in System Settings"
        case .failed(let msg): return "Trigger failed: \(msg)"
        }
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
                return .alreadyListening
            }
            guard isAccessibilityTrusted(prompt: false) else {
                return .needsAccessibilityPermission
            }

            // Ensure Skydive.app is running
            if NSRunningApplication.runningApplications(withBundleIdentifier: skydiveBundleID).isEmpty {
                let launched = await launchSkydiveApp()
                if launched {
                    try? await Task.sleep(nanoseconds: 1_500_000_000)
                }
            }

            // Release our mic first so LiveKitWebRTC opens cleanly without contention
            await releaseMic()
            try? await Task.sleep(nanoseconds: 80_000_000)

            // Send the configured global shortcut to summon Skydive (default Control + Space)
            await postKeyCombo(config.openSkydiveShortcut)

            guard config.ensureVoiceMode else {
                return .triggeredUnconfirmed
            }

            // If Skydive's saved launcher input is explicitly "typing", wait only briefly
            // before sending Command + D; if it is already "voice", give LiveKitWebRTC
            // more headroom to connect so we don't prematurely toggle it back to typing.
            let launcherInput = UserDefaults(suiteName: skydiveBundleID)?.string(forKey: "skydive.launcherInput")
            let initialWaitSec = (launcherInput == "typing") ? 0.5 : max(0.8, config.voiceVerifyTimeoutSeconds)
            let waitNs = UInt64(initialWaitSec * 1_000_000_000)
            if await waitForSkydiveMic(timeoutNs: waitNs) {
                return .triggeredVoiceConfirmed
            }

            // Skydive likely opened in typing mode; send Command + D once to switch to voice mode
            await postKeyCombo(config.voiceToggleShortcut)
            let confirmNs = UInt64(max(1.0, config.voiceVerifyTimeoutSeconds) * 1_000_000_000)
            if await waitForSkydiveMic(timeoutNs: confirmNs) {
                return .triggeredVoiceToggledConfirmed
            }
            return .triggeredUnconfirmed
        }
    }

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
            NSLog("[WakeDive] Failed to launch Skydive.app: %@", error.localizedDescription)
            return false
        }
    }

    private static func waitForSkydiveMic(timeoutNs: UInt64) async -> Bool {
        let step: UInt64 = 100_000_000 // 100 ms, only while verifying a trigger
        var elapsed: UInt64 = 0
        while elapsed < timeoutNs {
            if CoreAudioMonitor.isSkydiveListening() {
                return true
            }
            try? await Task.sleep(nanoseconds: step)
            elapsed += step
        }
        return CoreAudioMonitor.isSkydiveListening()
    }

    public static func postKeyCombo(_ combo: KeyCombo) async {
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
