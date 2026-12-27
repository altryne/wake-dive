import AppKit
import SwiftUI
import UniformTypeIdentifiers
import WakeDiveCore

struct SettingsView: View {
    @ObservedObject var controller: WakeDiveController
    @ObservedObject var settings: SettingsStore
    @State private var showAdvanced = false
    @State private var pairingStatus = PeerPairing.configured ? "Key saved" : "Pair to coordinate"

    private func pair(create: Bool) {
        let board = NSPasteboard.general
        let code = create ? PeerPairing.newCode() : (board.string(forType: .string) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard PeerPairing.save(code) else {
            pairingStatus = "Key not saved"
            return
        }
        controller.reloadPairing()
        if create {
            board.clearContents()
            board.setString(code, forType: .string)
        }
        pairingStatus = create ? "Key copied" : "Key saved"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            permissionBanners
            MeterRowView(meter: controller.meter, energyGateEnabled: settings.config.energyGateEnabled)
            Divider()
            quickActions
            Divider()
            sensitivityControl
            voiceMatchControl
            microphoneControl
            triggerControl
            DisclosureGroup("Power & Advanced", isExpanded: $showAdvanced) {
                advancedSection
                    .padding(.top, 6)
            }
            .font(.subheadline.weight(.medium))
            Divider()
            footer
        }
        .padding(14)
        .frame(width: 340)
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image(systemName: controller.state.symbolName)
                .font(.title2)
                .foregroundStyle(statusColor)
                .frame(width: 24)
            VStack(alignment: .leading, spacing: 1) {
                Text("Wake Dive")
                    .font(.headline)
                HStack(spacing: 6) {
                    Text(statusSubtitle)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if case .pausedForOtherApp(_, let bundleID) = controller.state {
                        Button("Ignore") { controller.ignoreMicApp(bundleID) }
                            .buttonStyle(.link)
                            .font(.caption)
                    }
                }
            }
            Spacer()
            Toggle("", isOn: $settings.config.enabled)
                .toggleStyle(.switch)
                .labelsHidden()
        }
    }

    private var statusColor: Color {
        switch controller.state {
        case .listening: return .green
        case .triggering: return .purple
        case .pausedForSkydive: return .blue
        case .needsMicrophonePermission, .error: return .orange
        default: return .secondary
        }
    }

    private var statusSubtitle: String {
        switch controller.state {
        case .listening(let dev, let buf):
            return "Listening · \(dev) (\(buf))"
        case .error(let msg):
            return msg
        default:
            return controller.state.label
        }
    }

    @ViewBuilder
    private var permissionBanners: some View {
        if !controller.hasMicPermission {
            HStack {
                Image(systemName: "mic.slash.fill").foregroundStyle(.orange)
                Text("Microphone access required.")
                    .font(.caption)
                Spacer()
                Button("Grant") { controller.requestMicrophonePermission() }
                    .controlSize(.small)
            }
            .padding(8)
            .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
        }
        if settings.config.triggerMode == .skydiveShortcut && !controller.hasAccessibilityPermission {
            HStack(alignment: .center, spacing: 8) {
                DraggableAppIcon(size: 32)
                    .frame(width: 32, height: 32)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Accessibility needed to send \(settings.config.openSkydiveShortcut.displayString).")
                        .font(.caption)
                    Text("Click Enable for the drag helper, or remove (−) and drag this icon in.")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Enable") { controller.requestAccessibilityPermission() }
                    .controlSize(.small)
            }
            .padding(8)
            .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
        }
        if settings.config.verifyWithOnDeviceSpeech && !controller.hasSpeechPermission && controller.supportsOnDeviceSpeech {
            HStack {
                Image(systemName: "checkmark.bubble.fill").foregroundStyle(.blue)
                Text("Enable on-device Speech to block false wakes (0% idle CPU).")
                    .font(.caption)
                Spacer()
                Button("Enable") { controller.requestSpeechPermission() }
                    .controlSize(.small)
            }
            .padding(8)
            .background(Color.blue.opacity(0.10), in: RoundedRectangle(cornerRadius: 6))
        } else if settings.config.verifyWithOnDeviceSpeech && controller.hasSpeechPermission,
                  let reason = controller.stage2UnavailableReason {
            HStack(spacing: 6) {
                Image(systemName: "info.circle.fill").foregroundStyle(.orange)
                Text("Speech double-check off (\(reason)). Using \(String(format: "%.2f", controller.modelDefaultCutoff)) cutoff.")
                    .font(.caption)
            }
            .padding(8)
            .background(Color.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 6))
        }
    }

    private static let recentWakeTimeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.timeStyle = .short
        f.dateStyle = .none
        return f
    }()

    private var quickActions: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Button {
                    controller.triggerManually()
                } label: {
                    Label("Wake Skydive (Voice)", systemImage: "waveform")
                }
                .controlSize(.small)
                Spacer()
                if !controller.lastOutcome.isEmpty {
                    Text(controller.lastOutcome)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
            }
            if let wake = controller.latestUnflaggedWake {
                HStack(spacing: 6) {
                    Image(systemName: "flag")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text("Woke at \(Self.recentWakeTimeFormatter.string(from: wake.timestamp))")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("False wake?") {
                        controller.openFalsePositivePanel(preselectEventID: wake.id)
                    }
                    .buttonStyle(.link)
                    .font(.caption2)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(Color.primary.opacity(0.045), in: RoundedRectangle(cornerRadius: 6, style: .continuous))
            } else if controller.latestWakeWasFlagged {
                HStack(spacing: 6) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.caption2)
                        .foregroundStyle(.green)
                    Text("Last wake logged as false positive")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("View…") {
                        controller.openFalsePositivePanel()
                    }
                    .buttonStyle(.link)
                    .font(.caption2)
                }
            }
        }
    }

    private var effectiveCutoff: Float {
        settings.config.cutoffOverride ?? controller.effectiveDefaultCutoff
    }

    private var sensitivityControl: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text("Detection threshold")
                    .font(.subheadline)
                Spacer()
                Text(String(format: "%.2f", effectiveCutoff))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                if settings.config.cutoffOverride != nil {
                    Button("Reset") { settings.config.cutoffOverride = nil }
                        .buttonStyle(.link)
                        .font(.caption)
                }
            }
            Slider(
                value: Binding(
                    get: { Double(effectiveCutoff) },
                    set: { settings.config.cutoffOverride = Float(($0 * 100).rounded() / 100) }
                ),
                in: 0.30...0.99
            )
            .controlSize(.small)
            HStack {
                Text("More sensitive").font(.caption2).foregroundStyle(.tertiary)
                Spacer()
                Text("Fewer false wakes").font(.caption2).foregroundStyle(.tertiary)
            }
        }
    }

    private var voiceMatchControl: some View {
        HStack(spacing: 8) {
            if controller.voiceSampleCount > 0 {
                Toggle("Voice Match", isOn: $settings.config.requireVoiceMatch)
                    .font(.subheadline)
                    .controlSize(.small)
                Spacer()
                Text("\(controller.voiceSampleCount) samples")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Button("Manage…") { controller.openVoiceEnrollment() }
                    .controlSize(.small)
            } else {
                VStack(alignment: .leading, spacing: 1) {
                    Toggle("Voice Match", isOn: $settings.config.requireVoiceMatch)
                        .font(.subheadline)
                        .controlSize(.small)
                    Text(settings.config.requireVoiceMatch ? "Set up to enable voice wakes" : "Anyone nearby can wake Skydive")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Set up…") { controller.openVoiceEnrollment() }
                    .controlSize(.small)
            }
        }
    }

    private var microphoneControl: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Microphone")
                .font(.subheadline)
            Picker("", selection: $settings.config.inputPolicy) {
                ForEach(InputDevicePolicy.allCases) { policy in
                    Text(policy.label).tag(policy)
                }
            }
            .labelsHidden()
            .controlSize(.small)

            if settings.config.inputPolicy == .specific {
                Picker("", selection: Binding(
                    get: { settings.config.specificInputUID ?? controller.availableDevices.first?.uid ?? "" },
                    set: { settings.config.specificInputUID = $0 }
                )) {
                    ForEach(controller.availableDevices) { dev in
                        Text("\(dev.name) (\(dev.badge))").tag(dev.uid)
                    }
                }
                .labelsHidden()
                .controlSize(.small)
            }
        }
    }

    private var triggerControl: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Wake action")
                .font(.subheadline)
            Picker("", selection: $settings.config.triggerMode) {
                ForEach(TriggerActionMode.allCases) { mode in
                    Text(mode.label).tag(mode)
                }
            }
            .labelsHidden()
            .controlSize(.small)

            switch settings.config.triggerMode {
            case .skydiveShortcut:
                HStack {
                    Text("Open Skydive")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer()
                    ShortcutRecorderButton(combo: $settings.config.openSkydiveShortcut)
                }
                Toggle("Ensure voice mode (send \(settings.config.voiceToggleShortcut.displayString) if needed)", isOn: $settings.config.ensureVoiceMode)
                    .font(.caption)
                    .controlSize(.small)
                if settings.config.ensureVoiceMode {
                    HStack {
                        Text("Voice toggle")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        ShortcutRecorderButton(combo: $settings.config.voiceToggleShortcut)
                    }
                }
            case .appleShortcut:
                TextField("Shortcut name", text: $settings.config.appleShortcutName)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
            case .shellCommand:
                TextField("Command (zsh -lc)", text: $settings.config.shellCommand)
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.small)
            }
        }
    }

    private var advancedSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Toggle("Double-check phrase on-device", isOn: $settings.config.verifyWithOnDeviceSpeech)
            Toggle("Pause while Skydive is listening", isOn: $settings.config.pauseDuringSkydive)
            Toggle("Pause when another app uses mic", isOn: $settings.config.pauseDuringOtherMicApps)
            if !settings.config.ignoredMicBundleIDs.isEmpty {
                HStack {
                    Text("Ignored mic apps (\(settings.config.ignoredMicBundleIDs.count))")
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Reset") { controller.clearIgnoredMicApps() }
                        .buttonStyle(.link)
                }
                .padding(.leading, 18)
            }
            Toggle("Pause when display is off or locked", isOn: $settings.config.pauseWhenDisplayOff)
            Toggle("Coordinate across devices on LAN", isOn: $settings.config.coordinateAcrossMacs)
            if settings.config.coordinateAcrossMacs {
                HStack {
                    Button("New key") { pair(create: true) }
                        .help("Replace the group key and copy it. Paste it on all other devices.")
                    Button("Paste key") { pair(create: false) }
                    Text(pairingStatus).font(.caption)
                }
                HStack {
                    Text("Active input window")
                        .foregroundStyle(.secondary)
                    Spacer()
                    Picker("", selection: $settings.config.activeInputWindowMinutes) {
                        Text("5 min").tag(5)
                        Text("15 min").tag(15)
                        Text("30 min").tag(30)
                        Text("60 min").tag(60)
                    }
                    .labelsHidden()
                    .frame(width: 96)
                }
                .padding(.leading, 18)
            }
            Toggle("Skip audio processing in silence (pre-roll)", isOn: $settings.config.energyGateEnabled)
            Toggle("Play subtle chime on wake", isOn: $settings.config.playTriggerChime)
            Toggle("Launch at login", isOn: Binding(
                get: { settings.launchAtLogin },
                set: { settings.launchAtLogin = $0 }
            ))
            HStack {
                Text("Audio buffer")
                Spacer()
                Picker("", selection: $settings.config.bufferFrames) {
                    Text("~85 ms (lowest power)").tag(UInt32(4096))
                    Text("~43 ms (balanced)").tag(UInt32(2048))
                    Text("~21 ms (lowest latency)").tag(UInt32(1024))
                }
                .labelsHidden()
                .frame(width: 190)
            }
            HStack {
                Text("Custom model")
                Spacer()
                Button("Choose .json…") { pickModelJSON() }
                if settings.config.customModelJSONPath != nil {
                    Button("Default") { settings.config.customModelJSONPath = nil }
                }
            }
            HStack(spacing: 6) {
                Text("Diagnostics")
                Spacer()
                Button(controller.savedFalsePositiveCount > 0 ? "False Positives (\(controller.savedFalsePositiveCount))…" : "False Positives…") {
                    controller.openFalsePositivePanel()
                }
                Button("Open Log…") { controller.openLogFile() }
            }
        }
        .font(.caption)
        .controlSize(.small)
    }

    private var footer: some View {
        HStack {
            Text(controller.modelSummary)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Spacer()
            Button("Quit") {
                NSApplication.shared.terminate(nil)
            }
            .controlSize(.small)
            .keyboardShortcut("q")
        }
    }

    private func pickModelJSON() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = false
        panel.message = "Select a microWakeWord v2 manifest (.json) next to its .tflite file."
        if panel.runModal() == .OK, let url = panel.url {
            settings.config.customModelJSONPath = url.path
        }
    }
}

struct ShortcutRecorderButton: View {
    @Binding var combo: KeyCombo
    @State private var recording = false
    @State private var monitor: Any?

    var body: some View {
        Button(recording ? "Press keys…" : combo.displayString) {
            if recording {
                stopRecording()
            } else {
                startRecording()
            }
        }
        .controlSize(.small)
        .onDisappear { stopRecording() }
    }

    private func startRecording() {
        recording = true
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { event in
            if event.keyCode == 53 { // Escape cancels
                stopRecording()
                return nil
            }
            var cgFlags: CGEventFlags = []
            if event.modifierFlags.contains(.control) { cgFlags.insert(.maskControl) }
            if event.modifierFlags.contains(.option) { cgFlags.insert(.maskAlternate) }
            if event.modifierFlags.contains(.shift) { cgFlags.insert(.maskShift) }
            if event.modifierFlags.contains(.command) { cgFlags.insert(.maskCommand) }
            guard !cgFlags.isEmpty else { return nil }
            combo = KeyCombo(keyCode: event.keyCode, modifierFlags: cgFlags)
            stopRecording()
            return nil
        }
    }

    private func stopRecording() {
        if let monitor {
            NSEvent.removeMonitor(monitor)
            self.monitor = nil
        }
        recording = false
    }
}

private struct MeterRowView: View {
    @ObservedObject var meter: MeterState
    let energyGateEnabled: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Level")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Spacer()
                Text((meter.gateOpen || !energyGateEnabled) ? String(format: "Score %.2f", meter.probability) : "Idle (gated)")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            GeometryReader { geo in
                let norm = max(0, min(1, Double((meter.rmsDb + 70) / 60)))
                let prob = max(0, min(1, Double(meter.probability)))
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.primary.opacity(0.08))
                    Capsule()
                        .fill(meter.gateOpen ? Color.accentColor.opacity(0.45) : Color.secondary.opacity(0.25))
                        .frame(width: geo.size.width * norm)
                    Capsule()
                        .fill(Color.purple)
                        .frame(width: geo.size.width * prob, height: 3)
                }
            }
            .frame(height: 6)
        }
    }
}
