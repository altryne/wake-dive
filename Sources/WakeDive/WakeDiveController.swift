import AVFoundation
import AppKit
import Combine
import Foundation
import WakeDiveCore

public enum ListenerState: Equatable {
    case stopped
    case pausedByUser
    case pausedForSkydive
    case pausedForOtherApp(name: String, bundleID: String)
    case pausedForDisplayOff
    case pausedForLockedScreen
    case pausedForInactiveSession
    case pausedForSleep
    case listening(deviceName: String, bufferFrames: UInt32)
    case triggering
    case needsMicrophonePermission
    case error(String)

    public var label: String {
        switch self {
        case .stopped: return "Stopped"
        case .pausedByUser: return "Paused"
        case .pausedForSkydive: return "Skydive Active"
        case .pausedForOtherApp(let app, _): return "Paused (\(app))"
        case .pausedForDisplayOff: return "Paused (Display Off)"
        case .pausedForLockedScreen: return "Paused (Locked)"
        case .pausedForInactiveSession: return "Paused (Inactive)"
        case .pausedForSleep: return "Sleeping"
        case .listening: return "Listening"
        case .triggering: return "Waking Skydive…"
        case .needsMicrophonePermission: return "Mic Permission Needed"
        case .error: return "Error"
        }
    }

    public var symbolName: String {
        switch self {
        case .listening: return "waveform.circle.fill"
        case .triggering: return "bolt.circle.fill"
        case .pausedForSkydive: return "bubble.left.and.waveform"
        case .pausedByUser, .pausedForOtherApp, .pausedForDisplayOff, .pausedForLockedScreen, .pausedForInactiveSession, .pausedForSleep, .stopped: return "waveform.slash"
        case .needsMicrophonePermission, .error: return "exclamationmark.triangle"
        }
    }

    public var isListening: Bool {
        if case .listening = self { return true }
        return false
    }
}

public final class MeterState: ObservableObject {
    @Published public var rmsDb: Float = -90
    @Published public var probability: Float = 0
    @Published public var gateOpen: Bool = false
    public init() {}
}

public final class WakeDiveController: ObservableObject {
    public let settings: SettingsStore
    public let meter = MeterState()

    @Published public private(set) var state: ListenerState = .stopped {
        didSet { syncHotVerificationFlags() }
    }
    @Published public private(set) var hasMicPermission: Bool = false
    @Published public private(set) var hasAccessibilityPermission: Bool = false
    @Published public private(set) var hasSpeechPermission: Bool = false
    @Published public private(set) var supportsOnDeviceSpeech: Bool = false
    @Published public private(set) var stage2UnavailableReason: String? = nil
    @Published public private(set) var isVoiceModelInstalled: Bool = false
    @Published public private(set) var voiceSampleCount: Int = 0
    @Published public private(set) var availableDevices: [AudioInputDevice] = []
    @Published public private(set) var modelSummary: String = "No model loaded"
    @Published public private(set) var modelDefaultCutoff: Float = 0.85
    @Published public private(set) var lastOutcome: String = ""
    @Published public private(set) var lastTriggerDate: Date? = nil
    @Published public private(set) var recentWakes: [RecentWakeEvent] = []
    @Published public private(set) var flaggedWakeIDs: Set<String> = []
    @Published public private(set) var quickFalseWake: RecentWakeEvent? = nil
    @Published public private(set) var latestWakeWasFlagged: Bool = false
    @Published public private(set) var savedFalsePositiveCount: Int = 0

    // Atomic-ish visibility gate: when popover is closed, zero main-thread meter updates are sent.
    private let meterLock = NSLock()
    private var _meterVisible: Bool = false
    public var isMeterVisible: Bool {
        get { meterLock.lock(); defer { meterLock.unlock() }; return _meterVisible }
        set { meterLock.lock(); _meterVisible = newValue; meterLock.unlock() }
    }

    // Snapshot of hot-path config accessed on audio processingQueue (protected by configLock).
    private let configLock = NSLock()
    private var hotConfig = WakeDiveConfig()

    private let capture = AudioCapture()
    private let monitor = CoreAudioMonitor()
    private let displayMonitor = DisplayMonitor()
    private let peerCoordinator = PeerCoordinator()
    private let gate = EnergyGate()
    private let speechVerifier = SpeechVerifier()
    public let speakerVerifier = SpeakerVerifier()
    public let falsePositiveStore = FalsePositiveStore()
    private var engine: MicroWakeWordEngine?
    private var loadedModelPath: String?
    private var targetWakePhrase: String = "Hey Skydive"

    // Pre-allocated 2.5 s rolling 16 kHz mono PCM16 ring buffer (80 KB, accessed strictly on processingQueue).
    private static let historyCapacity = 40_000
    private static let preRollTotalSamples = 13_600  // 0.85 s replayed when silence gate opens
    private static let preRollWarmupSamples = 8_000  // first 0.50 s warms PCAN/NR; last 0.35 s runs inference
    private var historyBuf = [Int16](repeating: 0, count: WakeDiveController.historyCapacity)
    private var preRollBuf = [Int16](repeating: 0, count: WakeDiveController.preRollTotalSamples)
    private var historyWriteIdx: Int = 0
    private var historyCount: Int = 0

    private var skydiveActive = false
    private var allOtherActiveApps: Set<AudioInputProcess> = []
    private var otherActiveApps: Set<AudioInputProcess> = []
    private var isSleeping = false
    private var isEnrollmentMode = false
    private var isTriggerInFlight = false
    private var isVerifyingInFlight = false {
        didSet {
            peerFlagLock.lock()
            _peerVerifying = isVerifyingInFlight
            peerFlagLock.unlock()
        }
    }
    private let peerFlagLock = NSLock()
    private var _peerVerifying = false
    private var _peerEligible = false
    public func reloadPairing() { peerCoordinator.reloadPairing() }
    private var _peerLastPeakDb: Float = -90
    private var _stage2Ready = false
    private var _voiceMatchActive = false
    private var _playbackMuted = false
    private let enrollmentLock = NSLock()
    private var _enrollmentHandler: ((UnsafeBufferPointer<Int16>, Float) -> Void)?
    private static let maxRecentWakes = 5
    public static let quickFalseWakeWindowSeconds: TimeInterval = 45
    private static let recentWakeBannerWindowSeconds: TimeInterval = 15 * 60
    private var pendingRecentWakeExpiryWork: DispatchWorkItem?

    public var latestUnflaggedWake: RecentWakeEvent? {
        guard let first = recentWakes.first,
              !flaggedWakeIDs.contains(first.id) else {
            return nil
        }
        let age = Date().timeIntervalSince(first.timestamp)
        return age >= -5 && age <= Self.recentWakeBannerWindowSeconds ? first : nil
    }

    /// Refreshes the 45-second quick-flag button and 15-minute flagged confirmation state.
    /// Schedules at most one one-shot work item while the popover is visible (zero idle timers).
    public func refreshRecentWakeState(now: Date = Date()) {
        pendingRecentWakeExpiryWork?.cancel()
        pendingRecentWakeExpiryWork = nil

        var nextQuick: RecentWakeEvent? = nil
        var nextFlagged = false
        var nextExpiryDelay: TimeInterval? = nil

        if let first = recentWakes.first {
            let age = now.timeIntervalSince(first.timestamp)
            if age >= -5 {
                if flaggedWakeIDs.contains(first.id) {
                    if age < Self.recentWakeBannerWindowSeconds {
                        nextFlagged = true
                        nextExpiryDelay = min(Self.recentWakeBannerWindowSeconds, Self.recentWakeBannerWindowSeconds - age)
                    }
                } else if age < Self.quickFalseWakeWindowSeconds {
                    nextQuick = first
                    nextExpiryDelay = min(Self.quickFalseWakeWindowSeconds, Self.quickFalseWakeWindowSeconds - age)
                }
            }
        }

        if quickFalseWake?.id != nextQuick?.id {
            quickFalseWake = nextQuick
        }
        if latestWakeWasFlagged != nextFlagged {
            latestWakeWasFlagged = nextFlagged
        }

        if isMeterVisible, let delay = nextExpiryDelay {
            let work = DispatchWorkItem { [weak self] in
                self?.refreshRecentWakeState()
            }
            pendingRecentWakeExpiryWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + delay + 0.05, execute: work)
        }
    }

    public var isStage2Active: Bool {
        settings.config.verifyWithOnDeviceSpeech && hasSpeechPermission && supportsOnDeviceSpeech && stage2UnavailableReason == nil
    }

    public var isVoiceMatchEnforced: Bool {
        settings.config.requireVoiceMatch && voiceSampleCount > 0 && isVoiceModelInstalled
    }

    public var activeInputDeviceName: String? {
        if case .listening(let dev, _) = state { return dev }
        return capture.currentStats() != nil ? availableDevices.first(where: { $0.isDefault })?.name : availableDevices.first?.name
    }

    public var effectiveDefaultCutoff: Float {
        isStage2Active ? min(modelDefaultCutoff, 0.90) : modelDefaultCutoff
    }
    private var cooldownUntil: Date = .distantPast
    private var pendingResumeWork: DispatchWorkItem?
    private var pendingRouteWork: DispatchWorkItem?
    private var lastMeterEmit: CFAbsoluteTime = 0
    private var cancellables = Set<AnyCancellable>()

    public init(settings: SettingsStore = SettingsStore()) {
        self.settings = settings
        self.hotConfig = settings.config

        settings.$config
            .dropFirst()
            .receive(on: DispatchQueue.main)
            .sink { [weak self] newCfg in
                self?.handleConfigChanged(newCfg)
            }
            .store(in: &cancellables)
    }

    public func start() {
        refreshPermissions()
        refreshVoiceMatchState()
        refreshFalsePositiveCount()
        refreshDevices()
        loadEngineIfNeeded()

        capture.onPCM16Chunk = { [weak self] samples in
            self?.processAudioOnWorkerQueue(samples)
        }
        capture.onRouteChanged = { [weak self] in
            self?.scheduleRouteRefresh()
        }
        capture.installHardwareListeners()

        monitor.onChange = { [weak self] active in
            self?.handleActiveMicProcessesChanged(active)
        }
        monitor.start()

        displayMonitor.onChange = { [weak self] displayState in
            self?.handleDisplayStateChanged(displayState)
        }
        displayMonitor.start()

        peerCoordinator.statusProvider = { [weak self] in
            guard let self else {
                return LocalPeerStatus(idleSeconds: 999_999, peakRmsDb: -90, displayAvailable: false, skydiveListening: false, recentlyClaimed: false, currentlyVerifying: false)
            }
            self.peerFlagLock.lock()
            let verifying = self._peerVerifying
            let eligible = self._peerEligible
            let peak = self._peerLastPeakDb
            self.peerFlagLock.unlock()
            let canTrigger = eligible && self.canTriggerOnThisMac()
            return LocalPeerStatus(
                idleSeconds: SystemIdle.secondsSinceLastInput() ?? 999_999,
                peakRmsDb: peak,
                displayAvailable: canTrigger && DisplayMonitor.snapshot().isDisplayAvailable,
                skydiveListening: CoreAudioMonitor.isSkydiveListening(),
                recentlyClaimed: false, // PeerCoordinator tracks its own lastClaimSentAt on-queue
                currentlyVerifying: canTrigger && verifying
            )
        }
        if settings.config.coordinateAcrossMacs {
            peerCoordinator.start()
        }

        let wsnc = NSWorkspace.shared.notificationCenter
        wsnc.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in
            self?.isSleeping = true
            self?.reconcile()
        }
        wsnc.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            self?.isSleeping = false
            self?.peerCoordinator.rebind()
            self?.scheduleReconcile(delay: 1.0)
        }

        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            requestMicrophonePermission()
        } else {
            reconcile()
        }
    }

    public func stop() {
        pendingResumeWork?.cancel()
        pendingRouteWork?.cancel()
        pendingRecentWakeExpiryWork?.cancel()
        pendingRecentWakeExpiryWork = nil
        capture.stop()
        capture.processingQueue.sync {
            FalsePositiveStore.zeroSamples(&self.historyBuf)
            FalsePositiveStore.zeroSamples(&self.preRollBuf)
            self.historyWriteIdx = 0
            self.historyCount = 0
        }
        recentWakes = []
        quickFalseWake = nil
        latestWakeWasFlagged = false
        capture.removeHardwareListeners()
        monitor.stop()
        displayMonitor.stop()
        peerCoordinator.stop()
        state = .stopped
    }

    public func refreshPermissions(reconcileIfMicChanged: Bool = false) {
        let newMic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let micChanged = newMic != hasMicPermission
        if micChanged { hasMicPermission = newMic }
        let newAX = SkydiveTrigger.isAccessibilityTrusted(prompt: false)
        if newAX != hasAccessibilityPermission { hasAccessibilityPermission = newAX }
        let newSpeech = SpeechVerifier.isAuthorized
        if newSpeech != hasSpeechPermission {
            hasSpeechPermission = newSpeech
            if newSpeech { stage2UnavailableReason = nil }
        }
        if !supportsOnDeviceSpeech || !newSpeech {
            let sup = SpeechVerifier.supportsOnDevice
            if sup != supportsOnDeviceSpeech { supportsOnDeviceSpeech = sup }
        }
        syncHotVerificationFlags()
        if reconcileIfMicChanged && micChanged {
            reconcile()
        }
    }

    public func refreshVoiceMatchState() {
        let installed = speakerVerifier.isModelInstalled
        if installed != isVoiceModelInstalled { isVoiceModelInstalled = installed }
        let count = speakerVerifier.sampleCount
        if count != voiceSampleCount { voiceSampleCount = count }
        syncHotVerificationFlags()
    }

    private func syncHotVerificationFlags() {
        let s2 = hasSpeechPermission && supportsOnDeviceSpeech && stage2UnavailableReason == nil
        let vm = settings.config.requireVoiceMatch && voiceSampleCount > 0 && isVoiceModelInstalled
        peerFlagLock.lock()
        _peerEligible = PeerPairing.eligible(listening: state.isListening, training: isEnrollmentMode,
                                             requiresVoice: settings.config.requireVoiceMatch, voiceReady: vm)
        _stage2Ready = s2
        _voiceMatchActive = vm
        peerFlagLock.unlock()
    }

    private func canTriggerOnThisMac() -> Bool {
        configLock.lock()
        let mode = hotConfig.triggerMode
        configLock.unlock()
        if mode == .skydiveShortcut {
            return SkydiveTrigger.isAccessibilityTrusted(prompt: false)
        }
        return true
    }

    @MainActor
    public func openVoiceEnrollment() {
        refreshPermissions()
        refreshVoiceMatchState()
        VoiceEnrollmentWindowController.shared.show(controller: self, settings: settings)
    }

    public func setEnrollmentMode(
        _ active: Bool,
        handler: ((UnsafeBufferPointer<Int16>, Float) -> Void)?
    ) {
        enrollmentLock.lock()
        _enrollmentHandler = active ? handler : nil
        enrollmentLock.unlock()
        isEnrollmentMode = active
        syncHotVerificationFlags()
        if active {
            pendingResumeWork?.cancel()
        } else {
            capture.processingQueue.async { [weak self] in
                self?.engine?.reset()
                self?.gate.reset()
                self?.historyWriteIdx = 0
                self?.historyCount = 0
            }
        }
        reconcile()
    }

    public func clearVoiceprint() {
        speakerVerifier.clearVoiceprint()
        refreshVoiceMatchState()
        WakeDiveLog.write("Cleared enrolled Voice Match voiceprint")
    }

    public func refreshFalsePositiveCount() {
        let count = falsePositiveStore.count()
        if count != savedFalsePositiveCount {
            savedFalsePositiveCount = count
        }
    }

    public func loadFalsePositives() -> [FalsePositiveReport] {
        let reports = falsePositiveStore.loadReports()
        if reports.count != savedFalsePositiveCount {
            savedFalsePositiveCount = reports.count
        }
        return reports
    }

    public func saveFalsePositive(
        event: RecentWakeEvent?,
        category: FalsePositiveCategory?,
        note: String,
        saveAudio: Bool
    ) throws -> FalsePositiveReport {
        let appVersion = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? "dev"
        let backend = engine?.backendName ?? "unknown"
        let modelName = engine?.modelURL.lastPathComponent ?? targetWakePhrase
        let report = try falsePositiveStore.save(
            event: event,
            category: category,
            note: note,
            saveAudio: saveAudio,
            appVersion: appVersion,
            backend: backend,
            modelName: modelName
        )
        if let event {
            flaggedWakeIDs.insert(event.id)
        }
        refreshRecentWakeState()
        refreshFalsePositiveCount()
        // Keep free-text notes out of the general log file; only log structured metadata.
        let scorePart = report.stage1Score.map { String(format: "score=%.3f", $0) } ?? "manual"
        let voicePart = report.voiceMatchScore.map { String(format: " voice=%.3f", $0) } ?? ""
        let catPart = report.category.map { " category=\($0.rawValue)" } ?? ""
        WakeDiveLog.write("False positive saved: id=\(report.id) \(scorePart)\(voicePart)\(catPart) audio=\(report.audioFile != nil ? "yes" : "no")")
        return report
    }

    public func deleteFalsePositive(id: String) throws {
        try falsePositiveStore.delete(id: id)
        flaggedWakeIDs.remove(id)
        refreshRecentWakeState()
        refreshFalsePositiveCount()
    }

    @MainActor
    public func openFalsePositivePanel(preselectEventID: String? = nil) {
        FalsePositiveWindowController.shared.show(controller: self, preselectEventID: preselectEventID)
    }

    public func setClipPlaybackMuted(_ muted: Bool) {
        peerFlagLock.lock()
        _playbackMuted = muted
        peerFlagLock.unlock()
        if !muted {
            capture.processingQueue.async { [weak self] in
                guard let self else { return }
                self.engine?.reset()
                self.gate.reset()
                FalsePositiveStore.zeroSamples(&self.historyBuf)
                self.historyWriteIdx = 0
                self.historyCount = 0
            }
        }
    }

    public func requestMicrophonePermission() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .audio) { [weak self] granted in
                DispatchQueue.main.async {
                    self?.hasMicPermission = granted
                    self?.reconcile()
                }
            }
        case .denied, .restricted:
            SkydiveTrigger.openMicrophoneSettings()
        case .authorized:
            hasMicPermission = true
            reconcile()
        @unknown default:
            break
        }
    }

    public func requestAccessibilityPermission() {
        _ = SkydiveTrigger.isAccessibilityTrusted(prompt: false)
        SkydiveTrigger.openAccessibilitySettings()
        AccessibilityHelperWindowController.shared.show { [weak self] in
            self?.refreshPermissions()
        }
    }

    public func requestSpeechPermission() {
        switch SpeechVerifier.authorizationStatus {
        case .notDetermined:
            SpeechVerifier.requestAuthorization { [weak self] granted in
                self?.hasSpeechPermission = granted
                self?.supportsOnDeviceSpeech = SpeechVerifier.supportsOnDevice
                self?.refreshPermissions()
            }
        case .denied, .restricted:
            SkydiveTrigger.openSpeechRecognitionSettings()
        case .authorized:
            hasSpeechPermission = true
        @unknown default:
            break
        }
    }

    public func openLogFile() {
        let url = WakeDiveLog.fileURL
        if !FileManager.default.fileExists(atPath: url.path) {
            WakeDiveLog.write("Log opened by user")
        }
        NSWorkspace.shared.open(url)
    }

    public func refreshDevices() {
        availableDevices = AudioCapture.listInputDevices()
    }

    public func toggleEnabled() {
        settings.config.enabled.toggle()
    }

    public func triggerManually() {
        if settings.config.coordinateAcrossMacs && canTriggerOnThisMac() {
            let idle = SystemIdle.secondsSinceLastInput() ?? 0
            peerCoordinator.broadcastClaim(idleSeconds: idle, peakRmsDb: 0)
        }
        fireTrigger(reason: "manual test")
    }

    public func ignoreMicApp(_ bundleID: String) {
        guard !bundleID.isEmpty, !settings.config.ignoredMicBundleIDs.contains(bundleID) else { return }
        settings.config.ignoredMicBundleIDs.append(bundleID)
        settings.config.ignoredMicBundleIDs.sort()
        WakeDiveLog.write("Ignored mic app: \(bundleID)")
    }

    public func clearIgnoredMicApps() {
        guard !settings.config.ignoredMicBundleIDs.isEmpty else { return }
        settings.config.ignoredMicBundleIDs = []
        WakeDiveLog.write("Cleared ignored mic apps")
    }

    private func handleConfigChanged(_ newCfg: WakeDiveConfig) {
        configLock.lock()
        let oldCfg = hotConfig
        hotConfig = newCfg
        configLock.unlock()

        if oldCfg.verifyWithOnDeviceSpeech != newCfg.verifyWithOnDeviceSpeech, newCfg.verifyWithOnDeviceSpeech {
            stage2UnavailableReason = nil
        }
        syncHotVerificationFlags()

        if oldCfg.customModelJSONPath != newCfg.customModelJSONPath {
            loadedModelPath = nil
            loadEngineIfNeeded()
        }

        if oldCfg.coordinateAcrossMacs != newCfg.coordinateAcrossMacs {
            if newCfg.coordinateAcrossMacs {
                peerCoordinator.start()
            } else {
                peerCoordinator.stop()
            }
        }

        if oldCfg.ignoredMicBundleIDs != newCfg.ignoredMicBundleIDs {
            let ignored = Set(newCfg.ignoredMicBundleIDs)
            otherActiveApps = allOtherActiveApps.filter { !ignored.contains($0.bundleID) }
        }

        let audioRestartNeeded =
            oldCfg.inputPolicy != newCfg.inputPolicy ||
            oldCfg.specificInputUID != newCfg.specificInputUID ||
            oldCfg.bufferFrames != newCfg.bufferFrames

        if audioRestartNeeded && state.isListening {
            capture.stop()
            state = .stopped
        }
        reconcile()
    }

    private func loadEngineIfNeeded() {
        guard let manifestURL = MicroWakeWordEngine.resolveDefaultManifestURL(customPath: settings.config.customModelJSONPath) else {
            engine = nil
            modelSummary = "Missing wake word model"
            state = .error("hey_skydive.json not found in Models/.")
            return
        }
        if loadedModelPath == manifestURL.path, engine != nil {
            return
        }
        do {
            let eng = try MicroWakeWordEngine(manifestURL: manifestURL)
            let bytes = (try? FileManager.default.attributesOfItem(atPath: eng.modelURL.path)[.size] as? Int) ?? 0
            capture.processingQueue.sync {
                self.engine = eng
                self.gate.reset()
            }
            self.loadedModelPath = manifestURL.path
            self.targetWakePhrase = eng.manifest.wakeWord
            self.modelDefaultCutoff = eng.defaultCutoff
            let tag = "Blood"
            self.modelSummary = String(format: "%@ · %d KB INT8 (%@)", eng.manifest.wakeWord, max(1, bytes / 1024), tag)
            WakeDiveLog.write("Loaded model: \(eng.manifest.wakeWord) (\(eng.modelURL.lastPathComponent), \(bytes) B, backend=\(eng.backendName), stride=\(eng.stride), win=\(eng.slidingWindowSize), cutoff=\(eng.defaultCutoff))")
        } catch {
            engine = nil
            modelSummary = "Load error"
            state = .error(error.localizedDescription)
        }
    }

    private func handleDisplayStateChanged(_ displayState: DisplayState) {
        WakeDiveLog.write("Display state: \(displayState.summary)")
        guard settings.config.pauseWhenDisplayOff else { return }
        if !displayState.isDisplayAvailable {
            pendingResumeWork?.cancel()
            reconcile()
        } else {
            // Brief settle delay when a display wakes or reconnects (e.g. USB-C monitor hub).
            scheduleReconcile(delay: 0.35)
        }
    }

    private func handleActiveMicProcessesChanged(_ active: Set<AudioInputProcess>) {
        let wasSkydive = skydiveActive
        let wasOther = !otherActiveApps.isEmpty
        let ignored = Set(settings.config.ignoredMicBundleIDs)
        skydiveActive = active.contains { CoreAudioMonitor.skydiveBundleIDs.contains($0.bundleID) }
        allOtherActiveApps = active.filter { !CoreAudioMonitor.skydiveBundleIDs.contains($0.bundleID) }
        otherActiveApps = allOtherActiveApps.filter { !ignored.contains($0.bundleID) }

        let nowSkydive = skydiveActive
        let nowOther = !otherActiveApps.isEmpty

        if nowSkydive || (settings.config.pauseDuringOtherMicApps && nowOther) {
            pendingResumeWork?.cancel()
            reconcile()
        } else if wasSkydive || wasOther {
            // Delay resume slightly after Skydive/other app closes its mic
            scheduleReconcile(delay: settings.config.resumeDelaySeconds)
        }
    }

    private func scheduleRouteRefresh() {
        pendingRouteWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.refreshDevices()
            if self.state.isListening {
                self.capture.stop()
                self.state = .stopped
            }
            self.reconcile()
        }
        pendingRouteWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35, execute: work)
    }

    private func scheduleReconcile(delay: Double) {
        pendingResumeWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.reconcile()
        }
        pendingResumeWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + max(0.05, delay), execute: work)
    }

    public func reconcile() {
        let cfg = settings.config
        if !isEnrollmentMode && !cfg.enabled {
            capture.stop()
            state = .pausedByUser
            return
        }
        if isSleeping {
            capture.stop()
            state = .pausedForSleep
            return
        }
        if !isEnrollmentMode && cfg.pauseWhenDisplayOff, let reason = displayMonitor.refresh(forceEmit: false).pauseReason {
            capture.stop()
            switch reason {
            case .displayOff: state = .pausedForDisplayOff
            case .screenLocked: state = .pausedForLockedScreen
            case .inactiveSession: state = .pausedForInactiveSession
            }
            return
        }
        if isTriggerInFlight {
            return
        }
        if !isEnrollmentMode && cfg.pauseDuringSkydive && skydiveActive {
            capture.stop()
            state = .pausedForSkydive
            return
        }
        if !isEnrollmentMode && cfg.pauseDuringOtherMicApps, let first = otherActiveApps.sorted(by: { $0.bundleID < $1.bundleID }).first {
            capture.stop()
            let short = first.bundleID.split(separator: ".").last.map(String.init) ?? first.bundleID
            state = .pausedForOtherApp(name: short, bundleID: first.bundleID)
            return
        }
        guard hasMicPermission else {
            capture.stop()
            state = .needsMicrophonePermission
            return
        }
        if engine == nil {
            loadEngineIfNeeded()
            if engine == nil { return }
        }
        if state.isListening {
            return
        }

        capture.processingQueue.sync {
            self.engine?.reset()
            self.gate.reset()
            self.historyWriteIdx = 0
            self.historyCount = 0
        }
        do {
            let dev = try capture.start(
                policy: cfg.inputPolicy,
                specificUID: cfg.specificInputUID,
                preferredBufferFrames: cfg.bufferFrames
            )
            let actual = capture.currentStats()?.actualBufferFrames ?? cfg.bufferFrames
            state = .listening(deviceName: dev.name, bufferFrames: actual)
        } catch {
            state = .error(error.localizedDescription)
        }
    }

    private func appendHistoryOnWorkerQueue(_ samples: UnsafeBufferPointer<Int16>) {
        guard let src = samples.baseAddress, samples.count > 0 else { return }
        let cap = Self.historyCapacity
        let n = samples.count
        if n >= cap {
            let start = n - cap
            historyBuf.withUnsafeMutableBufferPointer { dst in
                guard let base = dst.baseAddress else { return }
                memcpy(base, src + start, cap * MemoryLayout<Int16>.size)
            }
            historyWriteIdx = 0
            historyCount = cap
            return
        }
        let first = min(n, cap - historyWriteIdx)
        historyBuf.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            memcpy(base + historyWriteIdx, src, first * MemoryLayout<Int16>.size)
            if n > first {
                memcpy(base, src + first, (n - first) * MemoryLayout<Int16>.size)
            }
        }
        historyWriteIdx = (historyWriteIdx + n) % cap
        historyCount = min(cap, historyCount + n)
    }

    private func snapshotHistoryOnWorkerQueue() -> [Int16] {
        guard historyCount > 0 else { return [] }
        let cap = Self.historyCapacity
        var out = [Int16](repeating: 0, count: historyCount)
        let start = (historyWriteIdx - historyCount + cap) % cap
        let first = min(historyCount, cap - start)
        historyBuf.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                memcpy(d, s + start, first * MemoryLayout<Int16>.size)
                if historyCount > first {
                    memcpy(d + first, s, (historyCount - first) * MemoryLayout<Int16>.size)
                }
            }
        }
        return out
    }

    private func processAudioOnWorkerQueue(_ samples: UnsafeBufferPointer<Int16>) {
        enrollmentLock.lock()
        let enrollHandler = _enrollmentHandler
        enrollmentLock.unlock()
        if let enrollHandler {
            let db = Self.computeRmsDb(samples)
            enrollHandler(samples, db)
            return
        }

        guard let engine else { return }

        configLock.lock()
        let cfg = hotConfig
        configLock.unlock()

        peerFlagLock.lock()
        let stage2Ready = cfg.verifyWithOnDeviceSpeech && _stage2Ready
        let voiceMatchActive = cfg.requireVoiceMatch && _voiceMatchActive
        let playbackMuted = _playbackMuted
        peerFlagLock.unlock()
        if playbackMuted { return }

        let effectiveCutoff: Float? = cfg.cutoffOverride ?? (stage2Ready ? min(engine.defaultCutoff, 0.90) : nil)

        var runInf = true
        var didJustOpen = false
        let rmsDb: Float
        let gateOpen: Bool
        if cfg.energyGateEnabled {
            let g = gate.evaluate(
                samples: samples,
                floorDb: cfg.energyGateFloorDb,
                marginDb: cfg.energyGateMarginDb,
                hangoverSeconds: cfg.energyGateHangoverSeconds
            )
            runInf = g.runInference
            didJustOpen = g.didJustOpen
            rmsDb = gate.lastRmsDb
            gateOpen = gate.isOpen
            if g.resetModel {
                engine.reset(keepFrontendWarm: false)
            }
        } else {
            gateOpen = true
            rmsDb = isMeterVisible ? Self.computeRmsDb(samples) : -90
        }

        var preRollMaxMean: Float = 0
        var preRollTriggered = false
        if cfg.energyGateEnabled && didJustOpen && historyCount > 0 {
            // Replay up to 0.85 s captured before this chunk so PCAN warms up cleanly
            // and the soft leading consonant of "Hey" is never clipped.
            let nPre = copyHistoryTailOnWorkerQueue(into: &preRollBuf, maxSamples: Self.preRollTotalSamples)
            engine.reset(keepFrontendWarm: false)
            let warm = min(nPre, Self.preRollWarmupSamples)
            preRollBuf.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                if warm > 0 {
                    _ = engine.process(samples: UnsafeBufferPointer(start: base, count: warm), cutoff: effectiveCutoff, runInference: false)
                }
                if nPre > warm {
                    let pr = engine.process(samples: UnsafeBufferPointer(start: base + warm, count: nPre - warm), cutoff: effectiveCutoff, runInference: true)
                    preRollMaxMean = pr.maxMeanProbability
                    preRollTriggered = pr.triggered
                }
            }
        }

        // Always keep the pre-allocated 2.5 s rolling buffer in RAM so the user can
        // play back and optionally save a false-positive clip even when Stage 2 is off.
        _ = voiceMatchActive
        appendHistoryOnWorkerQueue(samples)

        var maxProb = preRollMaxMean
        var triggered = preRollTriggered
        if runInf {
            let res = engine.process(samples: samples, cutoff: effectiveCutoff, runInference: true)
            maxProb = max(maxProb, res.maxMeanProbability)
            triggered = triggered || res.triggered
        }

        if isMeterVisible {
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastMeterEmit >= 0.10 {
                lastMeterEmit = now
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.isMeterVisible else { return }
                    self.meter.rmsDb = rmsDb
                    self.meter.probability = maxProb
                    self.meter.gateOpen = gateOpen
                }
            }
        }

        if triggered {
            engine.reset(keepFrontendWarm: true)
            let shouldVerify = cfg.verifyWithOnDeviceSpeech
            let cutoffUsed = effectiveCutoff ?? engine.defaultCutoff
            let chunkDb = PeerElection.peakRmsDb(snapshotHistoryOnWorkerQueue(maxSamples: 19_200))
            DispatchQueue.main.async { [weak self] in
                guard let self, Date() >= self.cooldownUntil, !self.isTriggerInFlight, !self.isVerifyingInFlight else { return }
                self.handleStage1Detection(probability: maxProb, cutoffUsed: cutoffUsed, shouldVerify: shouldVerify, peakRmsDb: chunkDb)
            }
        }
    }

    private func copyHistoryTailOnWorkerQueue(into out: inout [Int16], maxSamples: Int) -> Int {
        let count = min(historyCount, min(maxSamples, out.count))
        guard count > 0 else { return 0 }
        let cap = Self.historyCapacity
        let start = (historyWriteIdx - count + cap) % cap
        let first = min(count, cap - start)
        historyBuf.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                memcpy(d, s + start, first * MemoryLayout<Int16>.size)
                if count > first {
                    memcpy(d + first, s, (count - first) * MemoryLayout<Int16>.size)
                }
            }
        }
        return count
    }

    private func snapshotHistoryOnWorkerQueue(maxSamples: Int) -> [Int16] {
        let count = min(historyCount, maxSamples)
        guard count > 0 else { return [] }
        let cap = Self.historyCapacity
        var out = [Int16](repeating: 0, count: count)
        let start = (historyWriteIdx - count + cap) % cap
        let first = min(count, cap - start)
        historyBuf.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                memcpy(d, s + start, first * MemoryLayout<Int16>.size)
                if count > first {
                    memcpy(d + first, s, (count - first) * MemoryLayout<Int16>.size)
                }
            }
        }
        return out
    }

    private static func computeRmsDb(_ samples: UnsafeBufferPointer<Int16>) -> Float {
        guard samples.count > 0, let base = samples.baseAddress else { return -90 }
        var sumSq: Double = 0
        for i in 0..<samples.count {
            let v = Double(base[i]) / 32768.0
            sumSq += v * v
        }
        return Float(20.0 * log10(max(sqrt(sumSq / Double(samples.count)), 1e-6)))
    }

    private func handleStage1Detection(probability: Float, cutoffUsed: Float, shouldVerify: Bool, peakRmsDb: Float) {
        if settings.config.pauseWhenDisplayOff && !displayMonitor.refresh(forceEmit: false).isDisplayAvailable {
            reconcile()
            return
        }
        if settings.config.requireVoiceMatch && (!speakerVerifier.isEnrolled || !speakerVerifier.isModelInstalled) {
            lastOutcome = "Set up Voice Match before waking by voice"
            cooldownUntil = Date().addingTimeInterval(2)
            return
        }
        // Never broadcast ARMED/CLAIM over LAN if this Mac lacks Accessibility permission
        // to act on the wake (otherwise an un-approved Mac can suppress an approved peer).
        if settings.config.triggerMode == .skydiveShortcut && !SkydiveTrigger.isAccessibilityTrusted(prompt: false) {
            hasAccessibilityPermission = false
            cooldownUntil = Date().addingTimeInterval(2.0)
            lastOutcome = "Grant Accessibility permission in System Settings"
            WakeDiveLog.write("Stage 1 hit skipped: Accessibility permission not granted (not claiming on LAN)")
            return
        }

        peerFlagLock.lock()
        _peerLastPeakDb = peakRmsDb
        peerFlagLock.unlock()

        let coordinate = settings.config.coordinateAcrossMacs
        let stage1Idle = SystemIdle.secondsSinceLastInput()
        if coordinate {
            // Broadcast ARMED in parallel with Stage 2 so a simultaneous wake on two Macs
            // negotiates with zero added delay when this Mac is active.
            peerCoordinator.broadcastArmed(idleSeconds: stage1Idle ?? 999_999, peakRmsDb: peakRmsDb)
        }

        let scoreStr = String(format: "%.3f", probability)
        let detectedAt = Date()
        let frontApp = NSWorkspace.shared.frontmostApplication.flatMap { $0.localizedName ?? $0.bundleIdentifier }
        let deviceName = activeInputDeviceName
        let runSpeech = shouldVerify && SpeechVerifier.isAuthorized && SpeechVerifier.supportsOnDevice && stage2UnavailableReason == nil
        let runVoice = settings.config.requireVoiceMatch

        if runSpeech || runVoice {
            isVerifyingInFlight = true
            let phrase = targetWakePhrase
            let speech = speechVerifier
            let speaker = speakerVerifier
            let voiceThreshold = settings.config.voiceMatchThreshold
            let cap = capture
            let checksDesc = [runSpeech ? "speech" : nil, runVoice ? "voice" : nil].compactMap { $0 }.joined(separator: "+")
            WakeDiveLog.write("Stage 1 hit (score=\(scoreStr), peak=\(String(format: "%.1f", peakRmsDb)) dBFS); capturing tail for \(checksDesc)")

            // Collect 120 ms of trailing audio so the end of "skydive" is inside the buffer.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
                guard let self else { return }
                var fullSnapshot: [Int16] = []
                cap.processingQueue.sync {
                    fullSnapshot = self.snapshotHistoryOnWorkerQueue(maxSamples: Self.historyCapacity)
                }
                let clipPCM = fullSnapshot
                let captured = clipPCM.count > 25_600 ? Array(clipPCM.suffix(25_600)) : clipPCM
                Task { [weak self] in
                    async let speechFuture: (SpeechVerificationResult, Int)? = {
                        guard runSpeech else { return nil }
                        let t0 = CFAbsoluteTimeGetCurrent()
                        let r = await speech.verify(pcm16: captured, targetPhrase: phrase, timeoutSeconds: 1.4)
                        return (r, Int((CFAbsoluteTimeGetCurrent() - t0) * 1000))
                    }()
                    async let voiceFuture: SpeakerVerificationResult? = {
                        guard runVoice else { return nil }
                        return await speaker.verify(pcm16: captured, threshold: voiceThreshold, preferredDevice: deviceName)
                    }()

                    let speechOut = await speechFuture
                    let voiceOut = await voiceFuture

                    await MainActor.run {
                        guard let self else { return }
                        func reject(_ outcome: String, cooldown: Double = 0.8) {
                            self.isVerifyingInFlight = false
                            if coordinate { self.peerCoordinator.broadcastCancel() }
                            self.cooldownUntil = Date().addingTimeInterval(cooldown)
                            self.lastOutcome = outcome
                        }

                        guard self.settings.config.enabled, !self.isSleeping, !self.skydiveActive else {
                            self.isVerifyingInFlight = false
                            if coordinate { self.peerCoordinator.broadcastCancel() }
                            return
                        }
                        if self.settings.config.pauseWhenDisplayOff && !self.displayMonitor.refresh(forceEmit: false).isDisplayAvailable {
                            self.isVerifyingInFlight = false
                            if coordinate { self.peerCoordinator.broadcastCancel() }
                            self.reconcile()
                            return
                        }

                        var reasonParts: [String] = ["wake word \(scoreStr)"]
                        var speechTranscript: String? = nil
                        var speechStatus = self.stage2UnavailableReason.map { "unavailable (\($0))" } ?? "skipped"
                        var voiceScore: Float? = nil
                        var voiceThrUsed: Float? = nil
                        var finalCutoff = cutoffUsed

                        if let (result, ms) = speechOut {
                            switch result {
                            case .accepted(let transcript):
                                WakeDiveLog.write("Stage 2 speech ACCEPTED in \(ms) ms (score=\(scoreStr), transcript=\"\(transcript)\")")
                                speechTranscript = transcript
                                speechStatus = "accepted"
                                reasonParts.append("verified \"\(transcript)\"")
                            case .rejected(let transcript):
                                WakeDiveLog.write("Stage 2 speech REJECTED in \(ms) ms (score=\(scoreStr), transcript=\"\(transcript)\")")
                                reject(transcript.isEmpty ? "Ignored (no speech)" : "Ignored: \"\(transcript)\"")
                                return
                            case .timedOut:
                                WakeDiveLog.write("Stage 2 speech TIMED OUT in \(ms) ms (score=\(scoreStr)); ignoring")
                                reject("Ignored (verify timeout)")
                                return
                            case .unavailable(let reason):
                                self.stage2UnavailableReason = reason
                                self.syncHotVerificationFlags()
                                let fallbackCutoff = self.settings.config.cutoffOverride ?? self.modelDefaultCutoff
                                finalCutoff = fallbackCutoff
                                speechStatus = "unavailable (\(reason))"
                                if probability < fallbackCutoff {
                                    WakeDiveLog.write("Stage 2 speech unavailable (\(reason)); score=\(scoreStr) below standalone cutoff \(String(format: "%.2f", fallbackCutoff)), ignoring")
                                    reject("Ignored (below \(String(format: "%.2f", fallbackCutoff)))")
                                    return
                                }
                                WakeDiveLog.write("Stage 2 speech unavailable (\(reason)); falling back to Stage 1 (score=\(scoreStr) >= \(String(format: "%.2f", fallbackCutoff)))")
                                reasonParts.append("stage 2 unavailable")
                            }
                        }

                        if let vResult = voiceOut {
                            switch vResult {
                            case .accepted(let sim, let thr, let ms):
                                WakeDiveLog.write(String(format: "Voice Match ACCEPTED in %d ms (sim=%.3f >= %.2f)", ms, sim, thr))
                                voiceScore = sim
                                voiceThrUsed = thr
                                reasonParts.append(String(format: "voice %.2f", sim))
                            case .rejected(let sim, let thr, let ms):
                                WakeDiveLog.write(String(format: "Voice Match REJECTED in %d ms (sim=%.3f < %.2f)", ms, sim, thr))
                                reject(String(format: "Ignored (other voice %.2f)", sim), cooldown: 1.0)
                                return
                            case .tooShort(let voicedMs):
                                WakeDiveLog.write("Voice Match REJECTED (too short: \(voicedMs) ms voiced)")
                                reject("Ignored (voice too short)")
                                return
                            case .failed(let msg):
                                WakeDiveLog.write("Voice Match FAILED (\(msg)); failing closed")
                                reject("Voice Match error", cooldown: 1.5)
                                return
                            case .notEnrolled, .modelNotInstalled:
                                reject("Voice Match unavailable")
                                return
                            }
                        }

                        let wakeEvent = RecentWakeEvent(
                            timestamp: detectedAt,
                            stage1Score: probability,
                            stage1Cutoff: finalCutoff,
                            peakRmsDb: peakRmsDb,
                            voiceMatchScore: voiceScore,
                            voiceMatchThreshold: voiceThrUsed,
                            speechTranscript: speechTranscript,
                            speechStatus: speechStatus,
                            deviceName: deviceName,
                            frontmostApp: frontApp,
                            pcm16: clipPCM
                        )
                        self.coordinateAndTrigger(reason: reasonParts.joined(separator: " "), peakRmsDb: peakRmsDb, event: wakeEvent)
                    }
                }
            }
        } else {
            isVerifyingInFlight = true
            var clipPCM: [Int16] = []
            capture.processingQueue.sync {
                clipPCM = self.snapshotHistoryOnWorkerQueue(maxSamples: Self.historyCapacity)
            }
            let speechStatus = stage2UnavailableReason.map { "unavailable (\($0))" } ?? "skipped"
            let wakeEvent = RecentWakeEvent(
                timestamp: detectedAt,
                stage1Score: probability,
                stage1Cutoff: cutoffUsed,
                peakRmsDb: peakRmsDb,
                speechStatus: speechStatus,
                deviceName: deviceName,
                frontmostApp: frontApp,
                pcm16: clipPCM
            )
            WakeDiveLog.write("Stage 1 hit (score=\(scoreStr), peak=\(String(format: "%.1f", peakRmsDb)) dBFS; stage 2 skipped)")
            coordinateAndTrigger(reason: "wake word (\(scoreStr))", peakRmsDb: peakRmsDb, event: wakeEvent)
        }
    }

    private func coordinateAndTrigger(reason: String, peakRmsDb: Float, event: RecentWakeEvent?) {
        let cfg = settings.config
        guard cfg.coordinateAcrossMacs && peerCoordinator.paired else {
            isVerifyingInFlight = false
            fireTrigger(reason: reason, event: event)
            return
        }

        let activeWindow = Double(max(1, cfg.activeInputWindowMinutes)) * 60.0
        let idleOpt = SystemIdle.secondsSinceLastInput()
        let myIdle = idleOpt ?? 999_999
        let isDormant = (idleOpt == nil) || (myIdle > activeWindow)

        Task { [weak self] in
            guard let self else { return }
            var decision: PeerDecision
            if isDormant {
                WakeDiveLog.write("Dormant Mac (idle=\(Int(myIdle))s > \(Int(activeWindow))s); checking LAN peers (250 ms)")
                decision = await self.peerCoordinator.probeAndDecide(
                    myIdle: myIdle,
                    myPeakDb: peakRmsDb,
                    activeWindowSeconds: activeWindow,
                    waitSeconds: 0.25
                )
            } else {
                decision = self.peerCoordinator.decideImmediately(
                    myIdle: myIdle,
                    myPeakDb: peakRmsDb,
                    activeWindowSeconds: activeWindow
                )
            }

            if case .waitForPeer(let peerID, let waitReason) = decision {
                WakeDiveLog.write("Peer check: \(waitReason)")
                decision = await self.peerCoordinator.waitForPeerResolution(
                    peerID: peerID,
                    myIdle: myIdle,
                    myPeakDb: peakRmsDb,
                    activeWindowSeconds: activeWindow,
                    isDormantProbe: isDormant,
                    timeoutSeconds: 0.65
                )
            }

            let finalDecision = decision
            await MainActor.run {
                self.isVerifyingInFlight = false
                guard self.settings.config.enabled, !self.isSleeping, !self.skydiveActive else {
                    self.peerCoordinator.broadcastCancel()
                    return
                }
                if self.settings.config.pauseWhenDisplayOff && !self.displayMonitor.refresh(forceEmit: false).isDisplayAvailable {
                    self.peerCoordinator.broadcastCancel()
                    self.reconcile()
                    return
                }
                switch finalDecision {
                case .proceed(let why):
                    WakeDiveLog.write("Peer check PROCEED: \(why)")
                    self.peerCoordinator.broadcastClaim(idleSeconds: myIdle, peakRmsDb: peakRmsDb)
                    self.fireTrigger(reason: reason, event: event)
                case .suppress(let why), .waitForPeer(_, let why):
                    WakeDiveLog.write("Peer check SUPPRESSED: \(why)")
                    self.peerCoordinator.broadcastCancel()
                    self.cooldownUntil = Date().addingTimeInterval(1.5)
                    self.lastOutcome = "Handled by other Mac"
                }
            }
        }
    }

    private func fireTrigger(reason: String, event: RecentWakeEvent? = nil) {
        guard !isTriggerInFlight else { return }
        isTriggerInFlight = true
        cooldownUntil = Date().addingTimeInterval(settings.config.cooldownSeconds)
        state = .triggering
        lastTriggerDate = Date()
        if let event {
            recentWakes.insert(event, at: 0)
            if recentWakes.count > Self.maxRecentWakes {
                recentWakes.removeLast(recentWakes.count - Self.maxRecentWakes)
            }
            refreshRecentWakeState()
        }
        WakeDiveLog.write("Triggering Skydive (\(reason))")

        let cfg = settings.config
        let eventID = event?.id
        Task { [weak self] in
            guard let self else { return }
            let cap = self.capture
            let outcome = await SkydiveTrigger.execute(config: cfg) {
                await MainActor.run {
                    cap.stop()
                }
            }
            await MainActor.run {
                self.isTriggerInFlight = false
                self.lastOutcome = outcome.summary
                if let eventID, let idx = self.recentWakes.firstIndex(where: { $0.id == eventID }) {
                    self.recentWakes[idx] = self.recentWakes[idx].withOutcome(outcome.summary)
                }
                self.refreshPermissions()
                WakeDiveLog.write("Trigger outcome: \(outcome.summary)")

                // Re-query Skydive active state immediately in case CoreAudio listener hasn't fired yet
                self.skydiveActive = CoreAudioMonitor.isSkydiveListening()
                if self.skydiveActive && cfg.pauseDuringSkydive {
                    self.state = .pausedForSkydive
                } else {
                    self.state = .stopped
                    self.scheduleReconcile(delay: cfg.cooldownSeconds)
                }
            }
        }
    }
}
