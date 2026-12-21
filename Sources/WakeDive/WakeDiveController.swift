import AVFoundation
import AppKit
import Combine
import Foundation
import WakeDiveCore

public enum ListenerState: Equatable {
    case stopped
    case pausedByUser
    case pausedForSkydive
    case pausedForOtherApp(String)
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
        case .pausedForOtherApp(let app): return "Paused (\(app))"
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

    @Published public private(set) var state: ListenerState = .stopped
    @Published public private(set) var hasMicPermission: Bool = false
    @Published public private(set) var hasAccessibilityPermission: Bool = false
    @Published public private(set) var hasSpeechPermission: Bool = false
    @Published public private(set) var supportsOnDeviceSpeech: Bool = false
    @Published public private(set) var availableDevices: [AudioInputDevice] = []
    @Published public private(set) var modelSummary: String = "No model loaded"
    @Published public private(set) var modelDefaultCutoff: Float = 0.85
    @Published public private(set) var lastOutcome: String = ""
    @Published public private(set) var lastTriggerDate: Date? = nil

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
    private let gate = EnergyGate()
    private let speechVerifier = SpeechVerifier()
    private var engine: MicroWakeWordEngine?
    private var loadedModelPath: String?
    private var targetWakePhrase: String = "Hey Skydive"

    // Pre-allocated 2.5 s rolling 16 kHz mono PCM16 ring buffer (80 KB, accessed strictly on processingQueue).
    private static let historyCapacity = 40_000
    private var historyBuf = [Int16](repeating: 0, count: WakeDiveController.historyCapacity)
    private var historyWriteIdx: Int = 0
    private var historyCount: Int = 0

    private var skydiveActive = false
    private var otherActiveApps: Set<AudioInputProcess> = []
    private var isSleeping = false
    private var isTriggerInFlight = false
    private var isVerifyingInFlight = false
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

        let wsnc = NSWorkspace.shared.notificationCenter
        wsnc.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in
            self?.isSleeping = true
            self?.reconcile()
        }
        wsnc.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            self?.isSleeping = false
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
        capture.stop()
        capture.removeHardwareListeners()
        monitor.stop()
        displayMonitor.stop()
        state = .stopped
    }

    public func refreshPermissions(reconcileIfMicChanged: Bool = false) {
        let newMic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        let micChanged = newMic != hasMicPermission
        if micChanged { hasMicPermission = newMic }
        let newAX = SkydiveTrigger.isAccessibilityTrusted(prompt: false)
        if newAX != hasAccessibilityPermission { hasAccessibilityPermission = newAX }
        let newSpeech = SpeechVerifier.isAuthorized
        if newSpeech != hasSpeechPermission { hasSpeechPermission = newSpeech }
        if !supportsOnDeviceSpeech || !newSpeech {
            let sup = SpeechVerifier.supportsOnDevice
            if sup != supportsOnDeviceSpeech { supportsOnDeviceSpeech = sup }
        }
        if reconcileIfMicChanged && micChanged {
            reconcile()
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
        _ = SkydiveTrigger.isAccessibilityTrusted(prompt: true)
        SkydiveTrigger.openAccessibilitySettings()
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
            self?.refreshPermissions()
        }
    }

    public func requestSpeechPermission() {
        switch SpeechVerifier.authorizationStatus {
        case .notDetermined:
            SpeechVerifier.requestAuthorization { [weak self] granted in
                self?.hasSpeechPermission = granted
                self?.supportsOnDeviceSpeech = SpeechVerifier.supportsOnDevice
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
        fireTrigger(reason: "manual test")
    }

    private func handleConfigChanged(_ newCfg: WakeDiveConfig) {
        configLock.lock()
        let oldCfg = hotConfig
        hotConfig = newCfg
        configLock.unlock()

        if oldCfg.customModelJSONPath != newCfg.customModelJSONPath {
            loadedModelPath = nil
            loadEngineIfNeeded()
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
        guard let dylibURL = MicroWakeWordEngine.resolveDefaultDylibURL() else {
            engine = nil
            modelSummary = "Missing libtensorflowlite_c.dylib"
            state = .error("libtensorflowlite_c.dylib not found. Run scripts/fetch_deps.sh.")
            return
        }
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
            let eng = try MicroWakeWordEngine(manifestURL: manifestURL, dylibURL: dylibURL, numThreads: 1)
            let bytes = (try? FileManager.default.attributesOfItem(atPath: eng.modelURL.path)[.size] as? Int) ?? 0
            capture.processingQueue.sync {
                self.engine = eng
                self.gate.reset()
            }
            self.loadedModelPath = manifestURL.path
            self.targetWakePhrase = eng.manifest.wakeWord
            self.modelDefaultCutoff = eng.defaultCutoff
            self.modelSummary = String(format: "%@ · %d KB INT8", eng.manifest.wakeWord, max(1, bytes / 1024))
            WakeDiveLog.write("Loaded model: \(eng.manifest.wakeWord) (\(eng.modelURL.lastPathComponent), \(bytes) B, stride=\(eng.info.stride), win=\(eng.slidingWindowSize), cutoff=\(eng.defaultCutoff))")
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
        skydiveActive = active.contains { CoreAudioMonitor.skydiveBundleIDs.contains($0.bundleID) }
        otherActiveApps = active.filter { !CoreAudioMonitor.skydiveBundleIDs.contains($0.bundleID) }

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
        if !cfg.enabled {
            capture.stop()
            state = .pausedByUser
            return
        }
        if isSleeping {
            capture.stop()
            state = .pausedForSleep
            return
        }
        if cfg.pauseWhenDisplayOff, let reason = displayMonitor.refresh(forceEmit: false).pauseReason {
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
        if cfg.pauseDuringSkydive && skydiveActive {
            capture.stop()
            state = .pausedForSkydive
            return
        }
        if cfg.pauseDuringOtherMicApps, let first = otherActiveApps.first {
            capture.stop()
            let short = first.bundleID.split(separator: ".").last.map(String.init) ?? first.bundleID
            state = .pausedForOtherApp(short)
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
        guard let engine else { return }

        configLock.lock()
        let cfg = hotConfig
        configLock.unlock()

        if cfg.verifyWithOnDeviceSpeech {
            appendHistoryOnWorkerQueue(samples)
        }

        var runInf = true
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
            rmsDb = gate.lastRmsDb
            gateOpen = gate.isOpen
            if g.resetModel {
                engine.reset(keepFrontendWarm: true)
            }
        } else {
            gateOpen = true
            rmsDb = isMeterVisible ? Self.computeRmsDb(samples) : -90
        }

        let res = engine.process(samples: samples, cutoff: cfg.cutoffOverride, runInference: runInf)

        if isMeterVisible {
            let now = CFAbsoluteTimeGetCurrent()
            if now - lastMeterEmit >= 0.10 {
                lastMeterEmit = now
                let prob = res.maxMeanProbability
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.isMeterVisible else { return }
                    self.meter.rmsDb = rmsDb
                    self.meter.probability = prob
                    self.meter.gateOpen = gateOpen
                }
            }
        }

        if res.triggered {
            engine.reset(keepFrontendWarm: true)
            let prob = res.maxMeanProbability
            let shouldVerify = cfg.verifyWithOnDeviceSpeech
            DispatchQueue.main.async { [weak self] in
                guard let self, Date() >= self.cooldownUntil, !self.isTriggerInFlight, !self.isVerifyingInFlight else { return }
                self.handleStage1Detection(probability: prob, shouldVerify: shouldVerify)
            }
        }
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

    private func handleStage1Detection(probability: Float, shouldVerify: Bool) {
        if settings.config.pauseWhenDisplayOff && !displayMonitor.refresh(forceEmit: false).isDisplayAvailable {
            reconcile()
            return
        }
        let scoreStr = String(format: "%.3f", probability)
        if shouldVerify && SpeechVerifier.isAuthorized && SpeechVerifier.supportsOnDevice {
            isVerifyingInFlight = true
            let phrase = targetWakePhrase
            let verifier = speechVerifier
            let cap = capture
            WakeDiveLog.write("Stage 1 hit (score=\(scoreStr)); capturing tail for on-device Stage-2 check")
            // Collect 180 ms of trailing audio so the end of "skydive" is inside the buffer.
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.18) { [weak self] in
                guard let self else { return }
                var snapshot: [Int16] = []
                cap.processingQueue.sync {
                    snapshot = self.snapshotHistoryOnWorkerQueue()
                }
                Task { [weak self] in
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let result = await verifier.verify(pcm16: snapshot, targetPhrase: phrase, timeoutSeconds: 1.4)
                    let ms = Int((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                    await MainActor.run {
                        guard let self else { return }
                        self.isVerifyingInFlight = false
                        guard self.settings.config.enabled, !self.isSleeping, !self.skydiveActive else { return }
                        if self.settings.config.pauseWhenDisplayOff && !self.displayMonitor.refresh(forceEmit: false).isDisplayAvailable {
                            self.reconcile()
                            return
                        }
                        switch result {
                        case .accepted(let transcript):
                            WakeDiveLog.write("Stage 2 ACCEPTED in \(ms) ms (score=\(scoreStr), transcript=\"\(transcript)\")")
                            self.fireTrigger(reason: "wake word \(scoreStr) verified \"\(transcript)\"")
                        case .rejected(let transcript):
                            WakeDiveLog.write("Stage 2 REJECTED in \(ms) ms (score=\(scoreStr), transcript=\"\(transcript)\")")
                            self.cooldownUntil = Date().addingTimeInterval(0.8)
                            self.lastOutcome = transcript.isEmpty ? "Ignored (no speech)" : "Ignored: \"\(transcript)\""
                        case .timedOut:
                            WakeDiveLog.write("Stage 2 TIMED OUT in \(ms) ms (score=\(scoreStr)); ignoring")
                            self.cooldownUntil = Date().addingTimeInterval(0.8)
                            self.lastOutcome = "Ignored (verify timeout)"
                        case .unavailable(let reason):
                            WakeDiveLog.write("Stage 2 unavailable (\(reason)); falling back to Stage 1 (score=\(scoreStr))")
                            self.fireTrigger(reason: "wake word \(scoreStr) (stage 2 unavailable)")
                        }
                    }
                }
            }
        } else {
            WakeDiveLog.write("Stage 1 hit (score=\(scoreStr); stage 2 skipped)")
            fireTrigger(reason: "wake word (\(scoreStr))")
        }
    }

    private func fireTrigger(reason: String) {
        guard !isTriggerInFlight else { return }
        isTriggerInFlight = true
        cooldownUntil = Date().addingTimeInterval(settings.config.cooldownSeconds)
        state = .triggering
        lastTriggerDate = Date()
        WakeDiveLog.write("Triggering Skydive (\(reason))")

        let cfg = settings.config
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
