import CMicroFrontend
import XCTest
@testable import WakeDiveCore

final class WakeDiveCoreTests: XCTestCase {
    func testRingBufferWraparound() {
        guard let rb = wd_ring_create(16) else {
            return XCTFail("wd_ring_create failed")
        }
        defer { wd_ring_destroy(rb) }

        let a: [Int16] = Array(1...10)
        XCTAssertEqual(a.withUnsafeBufferPointer { wd_ring_write(rb, $0.baseAddress, 10) }, 10)
        XCTAssertEqual(wd_ring_available(rb), 10)

        var out1 = [Int16](repeating: 0, count: 6)
        XCTAssertEqual(out1.withUnsafeMutableBufferPointer { wd_ring_read(rb, $0.baseAddress, 6) }, 6)
        XCTAssertEqual(out1, [1, 2, 3, 4, 5, 6])

        let b: [Int16] = Array(11...22)
        XCTAssertEqual(b.withUnsafeBufferPointer { wd_ring_write(rb, $0.baseAddress, 12) }, 12)
        XCTAssertEqual(wd_ring_available(rb), 16)

        var out2 = [Int16](repeating: 0, count: 16)
        XCTAssertEqual(out2.withUnsafeMutableBufferPointer { wd_ring_read(rb, $0.baseAddress, 16) }, 16)
        XCTAssertEqual(out2, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22])
        XCTAssertEqual(wd_ring_available(rb), 0)
    }

    func testEnergyGateClosesInSilenceAndOpensOnSpeech() {
        let gate = EnergyGate()
        let silence = [Int16](repeating: 0, count: 1600) // 100ms
        var closed = false
        for _ in 0..<25 {
            let res = silence.withUnsafeBufferPointer {
                gate.evaluate(samples: $0, floorDb: -50, marginDb: 6, hangoverSeconds: 1.0)
            }
            if !res.runInference {
                closed = true
                break
            }
        }
        XCTAssertTrue(closed, "Gate should close during sustained silence")

        var speech = [Int16](repeating: 0, count: 1600)
        for i in 0..<speech.count {
            speech[i] = Int16(sin(Double(i) * 0.2) * 8000.0)
        }
        let openRes = speech.withUnsafeBufferPointer {
            gate.evaluate(samples: $0, floorDb: -50, marginDb: 6, hangoverSeconds: 1.0)
        }
        XCTAssertTrue(openRes.runInference, "Gate should immediately reopen on speech-level audio")
    }

    func testEnergyGateAdaptsToSteadyRoomNoise() {
        let gate = EnergyGate()
        // Steady ~ -42 dBFS noise (amplitude ~ 260)
        var noise = [Int16](repeating: 0, count: 1600)
        for i in 0..<noise.count {
            noise[i] = (i % 2 == 0) ? 260 : -260
        }
        var closed = false
        for _ in 0..<400 {
            let res = noise.withUnsafeBufferPointer {
                gate.evaluate(samples: $0, floorDb: -50, marginDb: 6, hangoverSeconds: 0.8)
            }
            if !res.runInference {
                closed = true
                break
            }
        }
        XCTAssertTrue(closed, "Gate should adapt upward and eventually close on steady room HVAC noise")
    }

    func testKeyComboDisplayAndCodable() throws {
        XCTAssertEqual(KeyCombo.controlSpace.displayString, "⌃Space")
        XCTAssertEqual(KeyCombo.commandD.displayString, "⌘D")
        let data = try JSONEncoder().encode(KeyCombo.controlSpace)
        let decoded = try JSONDecoder().decode(KeyCombo.self, from: data)
        XCTAssertEqual(decoded, .controlSpace)
    }

    func testConfigRoundTrip() throws {
        var cfg = WakeDiveConfig()
        cfg.bufferFrames = 2048
        cfg.cutoffOverride = 0.77
        cfg.inputPolicy = .systemDefault
        let data = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(WakeDiveConfig.self, from: data)
        XCTAssertEqual(decoded, cfg)
    }

    func testBundledManifestLoadsAndSilenceDoesNotTrigger() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let manifest = root.appendingPathComponent("Models/hey_skydive.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: manifest.path), "Model manifest missing")

        let engine = try MicroWakeWordEngine(manifestURL: manifest, dylibURL: nil, numThreads: 1)
        XCTAssertTrue(engine.usingNativeNEON, "Expected bundled MixedNet model to use native NEON backend")
        XCTAssertEqual(engine.manifest.wakeWord, "Hey Skydive")
        XCTAssertEqual(engine.info.feature_size, 40)

        let oneSecSilence = [Int16](repeating: 0, count: 16000)
        for _ in 0..<5 {
            let res = oneSecSilence.withUnsafeBufferPointer { engine.process(samples: $0) }
            XCTAssertFalse(res.triggered)
            XCTAssertLessThan(res.maxMeanProbability, 0.2)
        }
    }

    func testNativeNEONMatchesTFLiteInterpreter() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let manifest = root.appendingPathComponent("Models/hey_skydive.json")
        let dylib = root.appendingPathComponent("Vendor/lib/libtensorflowlite_c.dylib")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: manifest.path), "Model manifest missing")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dylib.path), "TFLite dylib not present for parity check")

        let neon = try MicroWakeWordEngine(manifestURL: manifest, dylibURL: nil, numThreads: 1)
        setenv("WAKEDIVE_FORCE_TFLITE", "1", 1)
        defer { unsetenv("WAKEDIVE_FORCE_TFLITE") }
        let tflite = try MicroWakeWordEngine(manifestURL: manifest, dylibURL: dylib, numThreads: 1)
        XCTAssertTrue(neon.usingNativeNEON)
        XCTAssertFalse(tflite.usingNativeNEON)

        var state: UInt32 = 0xCAFEBABE
        var maxDiff: Float = 0
        for step in 0..<80 {
            var chunk = [Int16](repeating: 0, count: 480)
            for i in 0..<480 {
                state = state &* 1664525 &+ 1013904223
                let tone = sin(Double(step * 480 + i) * 0.14) * 6000.0
                let noise = Double(Int32(bitPattern: state) >> 20)
                chunk[i] = Int16(max(-32768.0, min(32767.0, tone + noise)))
            }
            let r1 = chunk.withUnsafeBufferPointer { neon.process(samples: $0) }
            let r2 = chunk.withUnsafeBufferPointer { tflite.process(samples: $0) }
            maxDiff = max(maxDiff, abs(r1.lastRawProbability - r2.lastRawProbability))
        }
        XCTAssertLessThanOrEqual(maxDiff, 0.008, "NEON MixedNet diverged from TFLite by \(maxDiff)")
    }

    func testSpeechVerifierMatchesWakePhrase() {
        let shouldMatch = [
            "Hey Skydive",
            "hey, sky dive!",
            "hey skydive open github",
            "um hey skydiver",
            "hay skydive",
            "a skydive",
            "okay skydive",
            "skydive",
        ]
        for s in shouldMatch {
            XCTAssertTrue(SpeechVerifier.matchesWakePhrase(s, target: "Hey Skydive"), "Expected match for: \(s)")
        }

        let shouldReject = [
            "",
            "hey spider man",
            "hey skype call mom",
            "hey style guide",
            "hey siri",
            "this kind of like a circus",
            "instead of asking it",
            "it's just based on it",
            "did comment",
            "that's not common's problem",
            "let us open skydive later",
            "skydive is awesome",
            "i went skydiving yesterday",
            "hey guys welcome to the show",
        ]
        for s in shouldReject {
            XCTAssertFalse(SpeechVerifier.matchesWakePhrase(s, target: "Hey Skydive"), "Expected reject for: \(s)")
        }
    }

    func testConfigV1Migration() throws {
        let v1JSON = """
        {
          "enabled": true,
          "voiceVerifyTimeoutSeconds": 1.4,
          "pauseDuringOtherMicApps": false,
          "energyGateEnabled": true,
          "playTriggerChime": true,
          "bufferFrames": 2048
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(WakeDiveConfig.self, from: v1JSON)
        XCTAssertEqual(decoded.configVersion, WakeDiveConfig.currentVersion)
        XCTAssertEqual(decoded.voiceVerifyTimeoutSeconds, 2.5)
        XCTAssertTrue(decoded.verifyWithOnDeviceSpeech)
        XCTAssertTrue(decoded.pauseDuringOtherMicApps)
        XCTAssertTrue(decoded.pauseWhenDisplayOff)
        XCTAssertFalse(decoded.energyGateEnabled)
        // Preserves user preferences
        XCTAssertTrue(decoded.playTriggerChime)
        XCTAssertEqual(decoded.bufferFrames, 2048)
    }

    func testConfigV2MigrationAndDisplayPauseOverride() throws {
        let v2JSON = """
        {
          "configVersion": 2,
          "enabled": true,
          "pauseDuringOtherMicApps": false
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(WakeDiveConfig.self, from: v2JSON)
        XCTAssertEqual(decoded.configVersion, WakeDiveConfig.currentVersion)
        XCTAssertFalse(decoded.pauseDuringOtherMicApps)
        XCTAssertTrue(decoded.pauseWhenDisplayOff)

        let v3OptOut = """
        {
          "configVersion": 3,
          "pauseWhenDisplayOff": false
        }
        """.data(using: .utf8)!
        let decodedOptOut = try JSONDecoder().decode(WakeDiveConfig.self, from: v3OptOut)
        XCTAssertFalse(decodedOptOut.pauseWhenDisplayOff)
    }

    func testDisplayStatePauseReasons() {
        let awake = DisplayState(activeDisplayCount: 1, onlineDisplayCount: 1, screensAsleep: false, screenLocked: false, sessionOnConsole: true)
        XCTAssertTrue(awake.isDisplayAvailable)
        XCTAssertNil(awake.pauseReason)

        let asleep = DisplayState(activeDisplayCount: 0, onlineDisplayCount: 1, screensAsleep: true, screenLocked: false, sessionOnConsole: true)
        XCTAssertFalse(asleep.isDisplayAvailable)
        XCTAssertEqual(asleep.pauseReason, .displayOff)

        let noDisplays = DisplayState(activeDisplayCount: 0, onlineDisplayCount: 0, screensAsleep: false, screenLocked: false, sessionOnConsole: true)
        XCTAssertEqual(noDisplays.pauseReason, .displayOff)

        let locked = DisplayState(activeDisplayCount: 1, onlineDisplayCount: 1, screensAsleep: false, screenLocked: true, sessionOnConsole: true)
        XCTAssertEqual(locked.pauseReason, .screenLocked)

        let inactive = DisplayState(activeDisplayCount: 1, onlineDisplayCount: 1, screensAsleep: false, screenLocked: false, sessionOnConsole: false)
        XCTAssertEqual(inactive.pauseReason, .inactiveSession)
    }

    func testConfigV4MigrationAndOverrides() throws {
        let v3JSON = """
        {
          "configVersion": 3,
          "pauseWhenDisplayOff": false,
          "ignoredMicBundleIDs": ["anomaly.hex"]
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(WakeDiveConfig.self, from: v3JSON)
        XCTAssertEqual(decoded.configVersion, WakeDiveConfig.currentVersion)
        XCTAssertFalse(decoded.pauseWhenDisplayOff)
        XCTAssertTrue(decoded.coordinateAcrossMacs)
        XCTAssertEqual(decoded.activeInputWindowMinutes, 30)
        XCTAssertEqual(decoded.ignoredMicBundleIDs, ["anomaly.hex"])

        let v4OptOut = """
        {
          "configVersion": 4,
          "coordinateAcrossMacs": false,
          "activeInputWindowMinutes": 15
        }
        """.data(using: .utf8)!
        let opt = try JSONDecoder().decode(WakeDiveConfig.self, from: v4OptOut)
        XCTAssertFalse(opt.coordinateAcrossMacs)
        XCTAssertEqual(opt.activeInputWindowMinutes, 15)
    }

    func testScaledBufferFrames() {
        XCTAssertEqual(AudioCapture.scaledBufferFrames(preferredAt48k: 4096, sampleRate: 48000), 4096)
        XCTAssertEqual(AudioCapture.scaledBufferFrames(preferredAt48k: 4096, sampleRate: 44100), 4096)
        XCTAssertEqual(AudioCapture.scaledBufferFrames(preferredAt48k: 4096, sampleRate: 16000), 1024)
        XCTAssertEqual(AudioCapture.scaledBufferFrames(preferredAt48k: 4096, sampleRate: 96000), 8192)
        XCTAssertEqual(AudioCapture.scaledBufferFrames(preferredAt48k: 1024, sampleRate: 16000), 256)
    }

    func testSkydiveVoiceUIAlreadyActive() {
        XCTAssertTrue(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Expand voice input | Expand voice input",
            "AXButton: Stop Skydive",
        ]))
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Stop Skydive",
            "AXButton: Speak to Skydive | Speak to Skydive",
        ]))
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Expand voice input",
            "AXButton: Speak to Skydive",
        ]))
    }

    func testPeerElectionRules() {
        let now = 1000.0
        let win = 1800.0 // 30 min

        // Active fast path proceeds with no peers
        if case .proceed = PeerElection.decide(myID: "macA", myIdle: 120, myPeakDb: -25, activeWindowSeconds: win, isDormantProbe: false, peers: [], now: now) {
        } else {
            XCTFail("Expected active Mac with no peers to proceed")
        }

        // Dormant probe proceeds when no peer responds (fail-open)
        if case .proceed = PeerElection.decide(myID: "macB", myIdle: 7200, myPeakDb: -25, activeWindowSeconds: win, isDormantProbe: true, peers: [], now: now) {
        } else {
            XCTFail("Expected dormant Mac with no peers to proceed")
        }

        // Dormant probe suppresses when an awake peer was used within 30 min
        let activePeer = PeerSnapshot(
            message: PeerMessage(kind: .status, deviceID: "macA", seq: 1, idleSeconds: 60, peakRmsDb: -90, displayAvailable: true, skydiveListening: false, recentlyClaimed: false, currentlyVerifying: false),
            receivedAt: now - 0.05
        )
        if case .suppress = PeerElection.decide(myID: "macB", myIdle: 7200, myPeakDb: -15, activeWindowSeconds: win, isDormantProbe: true, peers: [activePeer], now: now) {
        } else {
            XCTFail("Expected dormant Mac to yield to active awake peer")
        }

        // Locked/display-off peer does NOT suppress dormant Mac
        let lockedPeer = PeerSnapshot(
            message: PeerMessage(kind: .status, deviceID: "macA", seq: 2, idleSeconds: 10, peakRmsDb: -90, displayAvailable: false, skydiveListening: false, recentlyClaimed: false, currentlyVerifying: false),
            receivedAt: now - 0.05
        )
        if case .proceed = PeerElection.decide(myID: "macB", myIdle: 7200, myPeakDb: -20, activeWindowSeconds: win, isDormantProbe: true, peers: [lockedPeer], now: now) {
        } else {
            XCTFail("Expected display-off peer not to suppress awake dormant Mac")
        }

        // Any peer that already claimed within 5s suppresses even an active Mac
        let claimedPeer = PeerSnapshot(
            message: PeerMessage(kind: .claim, deviceID: "macA", seq: 3, idleSeconds: 500, peakRmsDb: -20, displayAvailable: true, skydiveListening: false, recentlyClaimed: true, currentlyVerifying: false),
            receivedAt: now - 1.0
        )
        if case .suppress = PeerElection.decide(myID: "macB", myIdle: 5, myPeakDb: -10, activeWindowSeconds: win, isDormantProbe: false, peers: [claimedPeer], now: now) {
        } else {
            XCTFail("Expected fresh claim to suppress duplicate trigger")
        }

        // Two active Macs hearing the same wake: fresher one outranks stale (20 min vs 10 s)
        let fresherArmed = PeerSnapshot(
            message: PeerMessage(kind: .armed, deviceID: "macZ", seq: 4, idleSeconds: 10, peakRmsDb: -30, displayAvailable: true, skydiveListening: false, recentlyClaimed: false, currentlyVerifying: true),
            receivedAt: now - 0.2
        )
        if case .waitForPeer(let id, _) = PeerElection.decide(myID: "macA", myIdle: 1200, myPeakDb: -15, activeWindowSeconds: win, isDormantProbe: false, peers: [fresherArmed], now: now) {
            XCTAssertEqual(id, "macZ")
        } else {
            XCTFail("Expected less-recent active Mac to wait on fresher armed peer")
        }

        // Two dormant Macs idle ~same time: louder (closer) mic wins
        let louderDormant = PeerSnapshot(
            message: PeerMessage(kind: .armed, deviceID: "macZ", seq: 5, idleSeconds: 7210, peakRmsDb: -15, displayAvailable: true, skydiveListening: false, recentlyClaimed: false, currentlyVerifying: true),
            receivedAt: now - 0.1
        )
        if case .waitForPeer(let id, _) = PeerElection.decide(myID: "macA", myIdle: 7200, myPeakDb: -28, activeWindowSeconds: win, isDormantProbe: true, peers: [louderDormant], now: now) {
            XCTAssertEqual(id, "macZ")
        } else {
            XCTFail("Expected quieter dormant Mac to yield to louder armed dormant peer")
        }
    }
}
