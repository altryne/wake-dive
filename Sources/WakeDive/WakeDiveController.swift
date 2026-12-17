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
        case .pausedByUser, .pausedForOtherApp, .pausedForSleep, .stopped: return "waveform.slash"
        case .needsMicrophonePermission, .error: return "exclamationmark.triangle"
        }
    }

    public var isListening: Bool {
        if case .listening = self { return true }
        return false
    }
}

public final class WakeDiveController: ObservableObject {
    public let settings: SettingsStore

    @Published public private(set) var state: ListenerState = .stopped
    @Published public private(set) var hasMicPermission: Bool = false
    @Published public private(set) var hasAccessibilityPermission: Bool = false
    @Published public private(set) var availableDevices: [AudioInputDevice] = []
    @Published public private(set) var modelSummary: String = "No model loaded"
    @Published public private(set) var modelDefaultCutoff: Float = 0.85
    @Published public private(set) var lastOutcome: String = ""
    @Published public private(set) var lastTriggerDate: Date? = nil
    @Published public private(set) var liveRmsDb: Float = -90
    @Published public private(set) var liveProbability: Float = 0
    @Published public private(set) var liveGateOpen: Bool = false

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
    private let gate = EnergyGate()
    private var engine: MicroWakeWordEngine?
    private var loadedModelPath: String?

    private var skydiveActive = false
    private var otherActiveApps: Set<AudioInputProcess> = []
    private var isSleeping = false
    private var isTriggerInFlight = false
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
        state = .stopped
    }

    public func refreshPermissions() {
        hasMicPermission = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        hasAccessibilityPermission = SkydiveTrigger.isAccessibilityTrusted(prompt: false)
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
            self.modelDefaultCutoff = eng.defaultCutoff
            self.modelSummary = String(format: "%@ · %d KB INT8", eng.manifest.wakeWord, max(1, bytes / 1024))
        } catch {
            engine = nil
            modelSummary = "Load error"
            state = .error(error.localizedDescription)
        }
    }

    private func handleActiveMicProcessesChanged(_ active: Set<AudioInputProcess>) {
        let wasSkydive = skydiveActive
        let wasOther = !otherActiveApps.isEmpty
        skydiveActive = active.contains { $0.bundleID == CoreAudioMonitor.skydiveBundleID }
        otherActiveApps = active.filter { $0.bundleID != CoreAudioMonitor.skydiveBundleID }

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

    private func processAudioOnWorkerQueue(_ samples: UnsafeBufferPointer<Int16>) {
        guard let engine else { return }

        configLock.lock()
        let cfg = hotConfig
        configLock.unlock()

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
            if now - lastMeterEmit >= 0.08 {
                lastMeterEmit = now
                let prob = res.maxMeanProbability
                DispatchQueue.main.async { [weak self] in
                    self?.liveRmsDb = rmsDb
                    self?.liveProbability = prob
                    self?.liveGateOpen = gateOpen
                }
            }
        }

        if res.triggered {
            engine.reset(keepFrontendWarm: true)
            let prob = res.maxMeanProbability
            DispatchQueue.main.async { [weak self] in
                guard let self, Date() >= self.cooldownUntil else { return }
                self.fireTrigger(reason: String(format: "wake word (%.2f)", prob))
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

    private func fireTrigger(reason: String) {
        guard !isTriggerInFlight else { return }
        isTriggerInFlight = true
        cooldownUntil = Date().addingTimeInterval(settings.config.cooldownSeconds)
        state = .triggering
        lastTriggerDate = Date()
        NSLog("[WakeDive] Triggering Skydive (%@)", reason)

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
                NSLog("[WakeDive] Trigger outcome: %@", outcome.summary)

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
