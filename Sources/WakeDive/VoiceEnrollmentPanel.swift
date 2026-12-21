import AppKit
import SwiftUI
import WakeDiveCore

/// Thread-safe endpoint detector for single-utterance enrollment/test clips.
/// Called strictly on `AudioCapture.processingQueue` while Voice Match is actively listening.
private final class UtteranceEndpointDetector: @unchecked Sendable {
    private let lock = NSLock()
    private var armed = false
    private let sampleRate = 16_000
    private let preRollCap = 5_600      // 0.35 s
    private let minSpeechSamples = 5_600 // 0.35 s
    private let trailingSilenceSamples = 7_200 // 0.45 s
    private let maxClipSamples = 38_400 // 2.40 s

    private var preRoll = [Int16](repeating: 0, count: 5_600)
    private var preRollWrite = 0
    private var preRollCount = 0
    private var recording: [Int16] = []
    private var isSpeaking = false
    private var onsetChunks = 0
    private var speechSamples = 0
    private var silenceSamples = 0
    private var noiseFloorDb: Float = -52.0
    private var warmupChunks = 0
    private var lastLevelEmit: CFAbsoluteTime = 0

    func arm() {
        lock.withLock {
            resetLocked()
            armed = true
        }
    }

    func disarm() {
        lock.withLock {
            armed = false
            resetLocked()
        }
    }

    private func resetLocked() {
        preRollWrite = 0
        preRollCount = 0
        recording.removeAll(keepingCapacity: true)
        isSpeaking = false
        onsetChunks = 0
        speechSamples = 0
        silenceSamples = 0
        noiseFloorDb = -52.0
        warmupChunks = 0
    }

    /// Processes a chunk and returns `(levelDbToEmit, finishedClip)`.
    func push(_ samples: UnsafeBufferPointer<Int16>, rmsDb: Float) -> (Float?, [Int16]?) {
        lock.withLock {
            guard armed else { return (nil, nil) }
            let count = samples.count
            guard count > 0, let base = samples.baseAddress else { return (nil, nil) }

            let now = CFAbsoluteTimeGetCurrent()
            var emitDb: Float?
            if now - lastLevelEmit >= 0.06 {
                lastLevelEmit = now
                emitDb = rmsDb
            }

            if !isSpeaking {
                // Brief 3-chunk noise-floor adaptation before arming onset
                if warmupChunks < 3 {
                    noiseFloorDb = warmupChunks == 0 ? min(-34.0, rmsDb) : (noiseFloorDb * 0.5 + min(-34.0, rmsDb) * 0.5)
                    warmupChunks += 1
                } else if rmsDb < noiseFloorDb {
                    noiseFloorDb = noiseFloorDb * 0.75 + rmsDb * 0.25
                } else {
                    noiseFloorDb = min(-34.0, noiseFloorDb * 0.96 + rmsDb * 0.04)
                }

                appendPreRoll(base, count: count)

                let onsetThr = max(noiseFloorDb + 7.5, -42.0)
                if rmsDb >= onsetThr {
                    onsetChunks += (rmsDb >= max(onsetThr + 8.0, -32.0)) ? 2 : 1
                    if onsetChunks >= 2 {
                        isSpeaking = true
                        speechSamples = count
                        silenceSamples = 0
                        recording = snapshotPreRoll()
                    }
                } else {
                    onsetChunks = 0
                }
                return (emitDb, nil)
            }

            recording.append(contentsOf: UnsafeBufferPointer(start: base, count: count))
            speechSamples += count

            let stayThr = max(noiseFloorDb + 4.0, -45.0)
            if rmsDb < stayThr {
                silenceSamples += count
            } else {
                silenceSamples = 0
            }

            if recording.count >= maxClipSamples || (speechSamples >= minSpeechSamples && silenceSamples >= trailingSilenceSamples) {
                let out = recording
                armed = false
                resetLocked()
                return (emitDb ?? -90, out)
            }
            return (emitDb, nil)
        }
    }

    private func appendPreRoll(_ src: UnsafePointer<Int16>, count: Int) {
        if count >= preRollCap {
            preRoll.withUnsafeMutableBufferPointer { dst in
                _ = memcpy(dst.baseAddress!, src + (count - preRollCap), preRollCap * MemoryLayout<Int16>.size)
            }
            preRollWrite = 0
            preRollCount = preRollCap
            return
        }
        let first = min(count, preRollCap - preRollWrite)
        preRoll.withUnsafeMutableBufferPointer { dst in
            _ = memcpy(dst.baseAddress! + preRollWrite, src, first * MemoryLayout<Int16>.size)
            if count > first {
                _ = memcpy(dst.baseAddress!, src + first, (count - first) * MemoryLayout<Int16>.size)
            }
        }
        preRollWrite = (preRollWrite + count) % preRollCap
        preRollCount = min(preRollCap, preRollCount + count)
    }

    private func snapshotPreRoll() -> [Int16] {
        guard preRollCount > 0 else { return [] }
        var out = [Int16](repeating: 0, count: preRollCount)
        let start = (preRollWrite - preRollCount + preRollCap) % preRollCap
        let first = min(preRollCount, preRollCap - start)
        preRoll.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                memcpy(dst.baseAddress!, src.baseAddress! + start, first * MemoryLayout<Int16>.size)
                if preRollCount > first {
                    memcpy(dst.baseAddress! + first, src.baseAddress!, (preRollCount - first) * MemoryLayout<Int16>.size)
                }
            }
        }
        return out
    }
}

@MainActor
final class VoiceEnrollmentViewModel: ObservableObject {
    enum Mode: Equatable {
        case idle
        case downloading(progress: Double, status: String)
        case enrolling(targetCount: Int, pausedAfterTake: Bool)
        case testing
    }

    struct TestBadge: Equatable {
        let matched: Bool
        let score: Float
        let threshold: Float
        let durationMs: Int
    }

    @Published var mode: Mode = .idle
    @Published var levelDb: Float = -90
    @Published var statusMessage: String = ""
    @Published var isWarning: Bool = false
    @Published var lastTest: TestBadge? = nil
    @Published var modelInstalled: Bool = false
    @Published var sampleCount: Int = 0
    @Published var isProcessingClip: Bool = false

    private weak var controller: WakeDiveController?
    private nonisolated let detector = UtteranceEndpointDetector()
    private var downloadTask: Task<Void, Never>?
    private var delayTask: Task<Void, Never>?

    func attach(to controller: WakeDiveController) {
        self.controller = controller
        syncFromController()
        controller.setEnrollmentMode(true) { [weak self] samples, rmsDb in
            self?.handleAudioOnWorkerQueue(samples, rmsDb: rmsDb)
        }
        // Automatically kick off enrollment if model is already installed and 0 samples exist
        if !modelInstalled {
            statusMessage = ""
        }
    }

    func detach() {
        stopActivity()
        downloadTask?.cancel()
        downloadTask = nil
        controller?.setEnrollmentMode(false, handler: nil)
    }

    func syncFromController() {
        guard let controller else { return }
        controller.refreshVoiceMatchState()
        modelInstalled = controller.isVoiceModelInstalled
        sampleCount = controller.voiceSampleCount
    }

    func startDownload() {
        guard let controller else { return }
        downloadTask?.cancel()
        isWarning = false
        statusMessage = ""
        mode = .downloading(progress: 0.02, status: "Downloading voice model (6.6 MB)…")
        downloadTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let verifier = controller.speakerVerifier
                _ = try await verifier.downloadAndInstallModel { [weak self] frac, label in
                    Task { @MainActor [weak self] in
                        guard let self, case .downloading = self.mode else { return }
                        self.mode = .downloading(progress: frac, status: label)
                    }
                }
                self.syncFromController()
                self.mode = .idle
                self.statusMessage = "Model ready. Click Start Recording and say \"Hey Skydive\"."
                self.isWarning = false
            } catch {
                self.mode = .idle
                self.isWarning = true
                self.statusMessage = error.localizedDescription
            }
        }
    }

    func startGuidedEnrollment() {
        let target = max(sampleCount + 1, SpeakerVerifier.recommendedSampleCount)
        let capped = min(target, SpeakerVerifier.maxSampleCount)
        beginEnrolling(targetCount: capped)
    }

    func addOneSample() {
        guard sampleCount < SpeakerVerifier.maxSampleCount else {
            isWarning = true
            statusMessage = "Maximum \(SpeakerVerifier.maxSampleCount) samples reached."
            return
        }
        beginEnrolling(targetCount: sampleCount + 1)
    }

    private func beginEnrolling(targetCount: Int) {
        guard let controller else { return }
        guard controller.hasMicPermission else {
            controller.requestMicrophonePermission()
            isWarning = true
            statusMessage = "Grant Microphone access first."
            return
        }
        stopActivity()
        lastTest = nil
        isWarning = false
        mode = .enrolling(targetCount: targetCount, pausedAfterTake: false)
        statusMessage = "Say \"Hey Skydive\" clearly…"
        armDetector()
    }

    func startTesting() {
        guard let controller, sampleCount > 0 else { return }
        guard controller.hasMicPermission else {
            controller.requestMicrophonePermission()
            return
        }
        stopActivity()
        isWarning = false
        lastTest = nil
        mode = .testing
        statusMessage = "Say \"Hey Skydive\" (or have someone else try)…"
        armDetector()
    }

    func stopActivity() {
        delayTask?.cancel()
        delayTask = nil
        disarmDetector()
        levelDb = -90
        isProcessingClip = false
        if case .downloading = mode {
            return
        }
        mode = .idle
    }

    func undoLastSample() {
        guard let controller else { return }
        do {
            try controller.speakerVerifier.removeLastSample()
            syncFromController()
            isWarning = false
            statusMessage = sampleCount == 0 ? "All samples cleared." : "Removed last sample (\(sampleCount) left)."
        } catch {
            isWarning = true
            statusMessage = error.localizedDescription
        }
    }

    func clearAllSamples() {
        stopActivity()
        controller?.clearVoiceprint()
        syncFromController()
        lastTest = nil
        isWarning = false
        statusMessage = "Voiceprint cleared. Voice Match is inactive until re-enrolled."
    }

    private func armDetector() {
        detector.arm()
    }

    private func disarmDetector() {
        detector.disarm()
    }

    private nonisolated func handleAudioOnWorkerQueue(_ samples: UnsafeBufferPointer<Int16>, rmsDb: Float) {
        let (emitDb, clip) = detector.push(samples, rmsDb: rmsDb)
        if let emitDb {
            Task { @MainActor [weak self] in
                self?.levelDb = emitDb
            }
        }
        if let clip {
            Task { @MainActor [weak self] in
                self?.handleCapturedClip(clip)
            }
        }
    }

    private func handleCapturedClip(_ clip: [Int16]) {
        guard let controller else { return }
        let currentMode = mode
        isProcessingClip = true
        let deviceName = controller.activeInputDeviceName ?? "Unknown Mic"
        let threshold = controller.settings.config.voiceMatchThreshold

        Task { [weak self] in
            guard let self else { return }
            switch currentMode {
            case .enrolling(let targetCount, _):
                do {
                    let res = try await controller.speakerVerifier.enroll(pcm16: clip, deviceName: deviceName)
                    await MainActor.run {
                        self.isProcessingClip = false
                        self.syncFromController()
                        controller.settings.config.requireVoiceMatch = true
                        let durStr = String(format: "%.1fs", res.voicedSeconds)
                        if let sim = res.consistencyWithExisting {
                            if sim < 0.25 {
                                self.isWarning = true
                                self.statusMessage = String(format: "Saved %d/%d (%@) · low match (%.2f). Tap Undo if that wasn't you.", res.totalCount, targetCount, durStr, sim)
                            } else {
                                self.isWarning = false
                                self.statusMessage = String(format: "Saved %d/%d (%@) · match %.2f", res.totalCount, targetCount, durStr, sim)
                            }
                        } else {
                            self.isWarning = false
                            self.statusMessage = "Saved 1/\(targetCount) (\(durStr))"
                        }

                        if res.totalCount >= targetCount {
                            self.mode = .idle
                            self.levelDb = -90
                            if !self.isWarning {
                                self.statusMessage = "Voice Match ready (\(res.totalCount) samples). Try Test Voice below."
                            }
                        } else {
                            self.mode = .enrolling(targetCount: targetCount, pausedAfterTake: true)
                            self.delayTask = Task { @MainActor [weak self] in
                                try? await Task.sleep(nanoseconds: 650_000_000)
                                guard let self, !Task.isCancelled,
                                      case .enrolling(let t, true) = self.mode else { return }
                                self.mode = .enrolling(targetCount: t, pausedAfterTake: false)
                                self.statusMessage = "Say \"Hey Skydive\" again (\(self.sampleCount + 1)/\(t))…"
                                self.isWarning = false
                                self.armDetector()
                            }
                        }
                    }
                } catch {
                    await MainActor.run {
                        self.isProcessingClip = false
                        self.isWarning = true
                        self.statusMessage = error.localizedDescription
                        if case .enrolling = self.mode {
                            self.armDetector()
                        }
                    }
                }

            case .testing:
                let result = await controller.speakerVerifier.verify(
                    pcm16: clip,
                    threshold: threshold,
                    preferredDevice: deviceName
                )
                await MainActor.run {
                    self.isProcessingClip = false
                    switch result {
                    case .accepted(let score, let thr, let ms):
                        self.lastTest = TestBadge(matched: true, score: score, threshold: thr, durationMs: ms)
                        self.isWarning = false
                        self.statusMessage = "Listening for another test…"
                    case .rejected(let score, let thr, let ms):
                        self.lastTest = TestBadge(matched: false, score: score, threshold: thr, durationMs: ms)
                        self.isWarning = false
                        self.statusMessage = "Listening for another test…"
                    case .tooShort:
                        self.isWarning = true
                        self.statusMessage = "Too short or quiet — try again."
                    case .notEnrolled, .modelNotInstalled:
                        self.mode = .idle
                    case .failed(let msg):
                        self.isWarning = true
                        self.statusMessage = msg
                    }
                    if case .testing = self.mode {
                        self.delayTask = Task { @MainActor [weak self] in
                            try? await Task.sleep(nanoseconds: 450_000_000)
                            guard let self, !Task.isCancelled, case .testing = self.mode else { return }
                            self.armDetector()
                        }
                    }
                }

            case .idle, .downloading:
                await MainActor.run { self.isProcessingClip = false }
            }
        }
    }
}

/// Floating window controller for enrolling and testing Voice Match.
/// Zero timers, zero audio taps, and zero Core ML memory while closed.
@MainActor
final class VoiceEnrollmentWindowController: NSObject, NSWindowDelegate {
    static let shared = VoiceEnrollmentWindowController()

    private var panel: NSPanel?
    private var viewModel: VoiceEnrollmentViewModel?

    func show(controller: WakeDiveController, settings: SettingsStore) {
        if let panel, let vm = viewModel {
            vm.attach(to: controller)
            panel.orderFrontRegardless()
            NSApp.activate(ignoringOtherApps: true)
            panel.makeKey()
            return
        }

        let vm = VoiceEnrollmentViewModel()
        vm.attach(to: controller)
        self.viewModel = vm

        let view = VoiceEnrollmentView(
            vm: vm,
            settings: settings,
            dismiss: { [weak self] in self?.close() }
        )
        let hosting = NSHostingController(rootView: view)
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 356, height: 390),
            styleMask: [.titled, .closable, .utilityWindow],
            backing: .buffered,
            defer: false
        )
        p.title = "Voice Match"
        p.isFloatingPanel = true
        p.level = .floating
        p.hidesOnDeactivate = false
        p.isMovableByWindowBackground = true
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        p.contentViewController = hosting
        p.delegate = self
        p.center()
        self.panel = p

        p.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)
        p.makeKey()
    }

    func close() {
        viewModel?.detach()
        panel?.orderOut(nil)
    }

    func windowWillClose(_ notification: Notification) {
        viewModel?.detach()
    }
}

private struct VoiceEnrollmentView: View {
    @ObservedObject var vm: VoiceEnrollmentViewModel
    @ObservedObject var settings: SettingsStore
    let dismiss: () -> Void

    private var isActivelyListening: Bool {
        switch vm.mode {
        case .enrolling(_, let paused): return !paused
        case .testing: return true
        default: return false
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: vm.sampleCount > 0 ? "person.wave.2.fill" : "person.wave.2")
                    .font(.title2)
                    .foregroundStyle(isActivelyListening ? Color.accentColor : .primary)
                    .frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Voice Match")
                        .font(.headline)
                    Text("Only wake Skydive when you say the phrase.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }

            if !vm.modelInstalled {
                modelDownloadView
            } else {
                enrollmentView
            }

            Spacer(minLength: 0)
            Divider()
            HStack {
                Text(vm.modelInstalled ? "100% on-device · ~4 ms on wake · 0% idle CPU" : "Apache-2.0 · 3D-Speaker CAM++")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                Spacer()
                Button("Done", action: dismiss)
                    .controlSize(.small)
                    .keyboardShortcut(.cancelAction)
            }
        }
        .padding(16)
        .frame(width: 356)
    }

    private var modelDownloadView: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Downloads the open-source 3D-Speaker CAM++ model (6.6 MB) once from GitHub Releases and verifies its SHA-256 checksum. After that, all voice matching stays completely offline.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if case .downloading(let progress, let status) = vm.mode {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: progress)
                    Text(status)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                Button {
                    vm.startDownload()
                } label: {
                    Label("Download & Set Up (6.6 MB)", systemImage: "arrow.down.circle.fill")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.regular)
            }

            if !vm.statusMessage.isEmpty {
                Text(vm.statusMessage)
                    .font(.caption)
                    .foregroundStyle(vm.isWarning ? .orange : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var enrollmentView: some View {
        VStack(alignment: .leading, spacing: 12) {
            // Progress card
            VStack(spacing: 10) {
                let target = max(SpeakerVerifier.recommendedSampleCount, vm.sampleCount)
                HStack(spacing: 8) {
                    ForEach(0..<min(target, 10), id: \.self) { i in
                        Circle()
                            .fill(i < vm.sampleCount ? Color.green : Color.primary.opacity(0.14))
                            .frame(width: 12, height: 12)
                    }
                    if target > 10 {
                        Text("+\(target - 10)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }

                Text(promptHeadline)
                    .font(.subheadline.weight(.medium))
                    .multilineTextAlignment(.center)

                // Live audio bar
                GeometryReader { geo in
                    let norm = isActivelyListening ? max(0, min(1, Double((vm.levelDb + 65) / 50))) : 0
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.primary.opacity(0.08))
                        Capsule()
                            .fill(Color.accentColor)
                            .frame(width: geo.size.width * norm)
                    }
                }
                .frame(height: 6)

                if let badge = vm.lastTest {
                    HStack(spacing: 6) {
                        Image(systemName: badge.matched ? "checkmark.circle.fill" : "xmark.circle.fill")
                        Text(String(format: "%@ · score %.2f (min %.2f, %d ms)",
                                    badge.matched ? "Match" : "Rejected",
                                    badge.score, badge.threshold, badge.durationMs))
                            .font(.caption.monospacedDigit().weight(.medium))
                    }
                    .foregroundStyle(badge.matched ? .green : .orange)
                }

                if !vm.statusMessage.isEmpty {
                    Text(vm.statusMessage)
                        .font(.caption)
                        .foregroundStyle(vm.isWarning ? .orange : .secondary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity)
            .padding(12)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

            // Primary controls
            HStack(spacing: 8) {
                if case .enrolling = vm.mode {
                    Button("Stop") { vm.stopActivity() }
                        .controlSize(.small)
                } else if case .testing = vm.mode {
                    Button("Stop Testing") { vm.stopActivity() }
                        .controlSize(.small)
                } else {
                    if vm.sampleCount < SpeakerVerifier.recommendedSampleCount {
                        Button {
                            vm.startGuidedEnrollment()
                        } label: {
                            Label(vm.sampleCount == 0 ? "Start Recording (5×)" : "Continue (\(vm.sampleCount)/5)", systemImage: "mic.fill")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                    } else {
                        Button {
                            vm.startTesting()
                        } label: {
                            Label("Test Voice", systemImage: "waveform.badge.magnifyingglass")
                        }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)

                        Button("+ Add Sample") { vm.addOneSample() }
                            .controlSize(.small)
                            .disabled(vm.sampleCount >= SpeakerVerifier.maxSampleCount)
                    }
                    if vm.sampleCount > 0 && vm.sampleCount < SpeakerVerifier.recommendedSampleCount {
                        Button("Test") { vm.startTesting() }
                            .controlSize(.small)
                    }
                }
                Spacer()
                if vm.sampleCount > 0, case .idle = vm.mode {
                    Button("Undo") { vm.undoLastSample() }
                        .buttonStyle(.link)
                        .font(.caption)
                }
            }

            if vm.sampleCount > 0 {
                Divider()
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Toggle("Require my voice to wake", isOn: $settings.config.requireVoiceMatch)
                            .font(.caption)
                            .controlSize(.small)
                        Spacer()
                        Button("Reset") { vm.clearAllSamples() }
                            .buttonStyle(.link)
                            .font(.caption)
                            .foregroundStyle(.red)
                    }

                    HStack {
                        Text("Strictness")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(strictnessLabel(settings.config.voiceMatchThreshold))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    Slider(
                        value: Binding(
                            get: { Double(settings.config.voiceMatchThreshold) },
                            set: { settings.config.voiceMatchThreshold = Float(($0 * 100).rounded() / 100) }
                        ),
                        in: 0.20...0.60
                    )
                    .controlSize(.small)
                    HStack {
                        Text("Relaxed (far mic)").font(.caption2).foregroundStyle(.tertiary)
                        Spacer()
                        Text("Strict (desk)").font(.caption2).foregroundStyle(.tertiary)
                    }
                }
            }
        }
    }

    private var promptHeadline: String {
        switch vm.mode {
        case .enrolling(let target, let paused):
            if paused { return "Got it!" }
            return "Say \"Hey Skydive\" (\(vm.sampleCount + 1) of \(target))"
        case .testing:
            return vm.isProcessingClip ? "Checking voice…" : "Listening for test phrase…"
        case .idle:
            if vm.sampleCount == 0 {
                return "Record \"Hey Skydive\" 5 times"
            } else if vm.sampleCount < SpeakerVerifier.recommendedSampleCount {
                return "\(vm.sampleCount) of \(SpeakerVerifier.recommendedSampleCount) samples saved"
            } else {
                return "\(vm.sampleCount) samples saved"
            }
        case .downloading:
            return "Preparing model…"
        }
    }

    private func strictnessLabel(_ v: Float) -> String {
        let name: String
        if v <= 0.29 { name = "Relaxed" }
        else if v <= 0.40 { name = "Balanced" }
        else { name = "Strict" }
        return String(format: "%@ (%.2f)", name, v)
    }
}
