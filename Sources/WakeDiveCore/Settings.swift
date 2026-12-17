import AppKit
import Combine
import CoreGraphics
import Foundation
import ServiceManagement

public enum InputDevicePolicy: String, Codable, CaseIterable, Identifiable {
    case builtInPreferred
    case systemDefault
    case specific

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .builtInPreferred: return "Built-in Mic (preserves AirPods audio)"
        case .systemDefault: return "System Default Input"
        case .specific: return "Specific Microphone"
        }
    }
}

public enum TriggerActionMode: String, Codable, CaseIterable, Identifiable {
    case skydiveShortcut
    case appleShortcut
    case shellCommand

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .skydiveShortcut: return "Skydive Hotkey (Voice Mode)"
        case .appleShortcut: return "Apple Shortcut"
        case .shellCommand: return "Shell Command"
        }
    }
}

public struct KeyCombo: Codable, Equatable {
    public var keyCode: UInt16
    public var modifierRawValue: UInt64

    public init(keyCode: UInt16, modifierFlags: CGEventFlags) {
        self.keyCode = keyCode
        self.modifierRawValue = modifierFlags.rawValue & KeyCombo.relevantMask.rawValue
    }

    public static let relevantMask: CGEventFlags = [
        .maskControl, .maskAlternate, .maskShift, .maskCommand
    ]

    public var modifierFlags: CGEventFlags {
        CGEventFlags(rawValue: modifierRawValue)
    }

    public static let controlSpace = KeyCombo(keyCode: 49, modifierFlags: .maskControl)
    public static let commandD = KeyCombo(keyCode: 2, modifierFlags: .maskCommand)

    public var displayString: String {
        var s = ""
        let f = modifierFlags
        if f.contains(.maskControl) { s += "⌃" }
        if f.contains(.maskAlternate) { s += "⌥" }
        if f.contains(.maskShift) { s += "⇧" }
        if f.contains(.maskCommand) { s += "⌘" }
        s += KeyCombo.keyName(for: keyCode)
        return s
    }

    public static func keyName(for code: UInt16) -> String {
        let map: [UInt16: String] = [
            0: "A", 1: "S", 2: "D", 3: "F", 4: "H", 5: "G", 6: "Z", 7: "X", 8: "C", 9: "V",
            11: "B", 12: "Q", 13: "W", 14: "E", 15: "R", 16: "Y", 17: "T",
            18: "1", 19: "2", 20: "3", 21: "4", 22: "6", 23: "5", 24: "=", 25: "9", 26: "7",
            27: "-", 28: "8", 29: "0", 30: "]", 31: "O", 32: "U", 33: "[", 34: "I", 35: "P",
            36: "↩", 37: "L", 38: "J", 39: "'", 40: "K", 41: ";", 42: "\\", 43: ",", 44: "/",
            45: "N", 46: "M", 47: ".", 48: "⇥", 49: "Space", 50: "`", 51: "⌫", 53: "⎋",
            96: "F5", 97: "F6", 98: "F7", 99: "F3", 100: "F8", 101: "F9", 103: "F11",
            105: "F13", 109: "F10", 111: "F12", 118: "F4", 120: "F2", 122: "F1",
        ]
        return map[code] ?? "Key(\(code))"
    }
}

public struct WakeDiveConfig: Codable, Equatable {
    public var enabled: Bool = true
    public var inputPolicy: InputDevicePolicy = .builtInPreferred
    public var specificInputUID: String? = nil
    public var bufferFrames: UInt32 = 4096

    // nil uses the probability_cutoff from the loaded model's JSON manifest
    public var cutoffOverride: Float? = nil
    // micro_frontend + 60 KB INT8 MixedNet uses ~0.06% of one core continuously,
    // so the silence gate defaults to off to guarantee zero clipping of quiet utterances.
    public var energyGateEnabled: Bool = false
    public var energyGateFloorDb: Float = -50.0
    public var energyGateMarginDb: Float = 6.0
    public var energyGateHangoverSeconds: Double = 1.8

    public var pauseDuringSkydive: Bool = true
    public var pauseDuringOtherMicApps: Bool = false
    public var resumeDelaySeconds: Double = 0.7
    public var cooldownSeconds: Double = 2.5

    public var triggerMode: TriggerActionMode = .skydiveShortcut
    public var openSkydiveShortcut: KeyCombo = .controlSpace
    public var ensureVoiceMode: Bool = true
    public var voiceToggleShortcut: KeyCombo = .commandD
    public var voiceVerifyTimeoutSeconds: Double = 2.2
    public var appleShortcutName: String = "Open Skydive"
    public var shellCommand: String = ""
    public var playTriggerChime: Bool = false
    public var customModelJSONPath: String? = nil

    public init() {}
}

public final class SettingsStore: ObservableObject {
    private static let key = "com.altryne.wakedive.config.v1"
    private let defaults: UserDefaults

    @Published public var config: WakeDiveConfig {
        didSet {
            if oldValue != config {
                save()
            }
        }
    }

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.key),
           let decoded = try? JSONDecoder().decode(WakeDiveConfig.self, from: data) {
            self.config = decoded
        } else {
            self.config = WakeDiveConfig()
        }
    }

    private func save() {
        if let data = try? JSONEncoder().encode(config) {
            defaults.set(data, forKey: Self.key)
        }
    }

    public var launchAtLogin: Bool {
        get {
            SMAppService.mainApp.status == .enabled
        }
        set {
            do {
                if newValue {
                    try SMAppService.mainApp.register()
                } else {
                    try SMAppService.mainApp.unregister()
                }
            } catch {
                NSLog("[WakeDive] launchAtLogin update failed: %@", error.localizedDescription)
            }
            objectWillChange.send()
        }
    }
}
