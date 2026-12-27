import AVFoundation
import Foundation
import XCTest
@testable import WakeDiveCore

final class WakeDiveCoreTests: XCTestCase {
    func testAuthenticatedPeerEnvelope() {
        let key = String(repeating: "0123456789abcdef", count: 4)
        var auth = PeerEnvelope(key)!
        let body = Data("{}".utf8)
        let packet = auth.seal(body, now: 1700000000)
        XCTAssertEqual(Array(packet.suffix(32)), [70, 203, 38, 199, 65, 70, 181, 253, 144, 254, 122, 164, 161, 18, 118, 201, 168, 185, 207, 76, 66, 76, 133, 239, 123, 21, 75, 44, 236, 121, 10, 218])
        var bad = packet
        bad[12] ^= 1
        XCTAssertNil(auth.open(bad, now: 1700000000))
        XCTAssertNil(auth.open(packet, now: 1700000006))
        XCTAssertNil(auth.open(packet, now: 1699999994))
        XCTAssertEqual(auth.open(packet, now: 1700000000), body)
        XCTAssertNil(auth.open(packet, now: 1700000001))
        XCTAssertNil(auth.open(Data("WDV1{}".utf8), now: 1700000000))
        XCTAssertNil(PeerEnvelope(""))
    }

    func testPeerEligibility() {
        XCTAssertFalse(PeerPairing.eligible(listening: true, training: false, requiresVoice: true, voiceReady: false))
        XCTAssertFalse(PeerPairing.eligible(listening: false, training: false, requiresVoice: false, voiceReady: false))
        XCTAssertFalse(PeerPairing.eligible(listening: true, training: true, requiresVoice: false, voiceReady: true))
        XCTAssertTrue(PeerPairing.eligible(listening: true, training: false, requiresVoice: true, voiceReady: true))
    }

    func testRingBufferWraparound() {
        let rb = AudioRing(16)

        let a: [Int16] = Array(1...10)
        XCTAssertEqual(a.withUnsafeBufferPointer { rb.write($0.baseAddress, 10) }, 10)
        XCTAssertEqual(rb.available, 10)

        var out1 = [Int16](repeating: 0, count: 6)
        XCTAssertEqual(out1.withUnsafeMutableBufferPointer { rb.read($0.baseAddress, 6) }, 6)
        XCTAssertEqual(out1, [1, 2, 3, 4, 5, 6])

        let b: [Int16] = Array(11...22)
        XCTAssertEqual(b.withUnsafeBufferPointer { rb.write($0.baseAddress, 12) }, 12)
        XCTAssertEqual(rb.available, 16)

        var out2 = [Int16](repeating: 0, count: 16)
        XCTAssertEqual(out2.withUnsafeMutableBufferPointer { rb.read($0.baseAddress, 16) }, 16)
        XCTAssertEqual(out2, [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22])
        XCTAssertEqual(rb.available, 0)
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

        let engine = try MicroWakeWordEngine(manifestURL: manifest)
        XCTAssertEqual(engine.backendName, "blood-mixednet")
        XCTAssertEqual(engine.manifest.wakeWord, "Hey Skydive")
        XCTAssertEqual(engine.stride, 3)

        let oneSecSilence = [Int16](repeating: 0, count: 16000)
        for _ in 0..<5 {
            let res = oneSecSilence.withUnsafeBufferPointer { engine.process(samples: $0) }
            XCTAssertFalse(res.triggered)
            XCTAssertLessThan(res.maxMeanProbability, 0.2)
        }
    }

    func testBloodChunkingAndReset() throws {
        let manifest = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("Models/hey_skydive.json")
        let engine = try MicroWakeWordEngine(manifestURL: manifest)
        let pcm = (0..<16000).map { Int16(truncatingIfNeeded: $0 * 5311) }
        let all = pcm.withUnsafeBufferPointer { engine.process(samples: $0) }
        XCTAssertEqual(all.inferencesRun, 32)
        engine.reset()
        var count = 0
        var peak: Float = 0
        for start in stride(from: 0, to: pcm.count, by: 731) {
            let chunk = Array(pcm[start..<min(start + 731, pcm.count)])
            let result = chunk.withUnsafeBufferPointer { engine.process(samples: $0) }
            count += result.inferencesRun
            peak = max(peak, result.maxMeanProbability)
        }
        XCTAssertEqual(count, all.inferencesRun)
        XCTAssertEqual(peak, all.maxMeanProbability)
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
        XCTAssertTrue(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Cancel voice connection",
            "AXButton: Stop Skydive",
        ]))
        XCTAssertTrue(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Starting voice",
        ]))
        XCTAssertTrue(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Mute microphone",
            "AXButton: Mute Remote Playback",
        ]))
        // Disconnected "Control computer" pill shows Stop Skydive + Speak to Skydive
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Stop Skydive",
            "AXButton: Speak to Skydive | Speak to Skydive",
        ]))
        XCTAssertTrue(SkydiveTrigger.hasDormantVoicePrompt(buttonSummaries: [
            "AXButton: Stop Skydive",
            "AXButton: Speak to Skydive | Speak to Skydive",
        ]))
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Expand voice input",
            "AXButton: Speak to Skydive",
        ]))
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Unmute microphone",
        ]))
        XCTAssertFalse(SkydiveTrigger.isVoiceUIAlreadyActive(buttonSummaries: [
            "AXButton: Unmute Remote Playback",
        ]))
        XCTAssertFalse(SkydiveTrigger.hasDormantVoicePrompt(buttonSummaries: [
            "AXButton: Unmute Remote Playback",
            "AXButton: Expand voice input",
        ]))
        XCTAssertTrue(SkydiveTrigger.shouldSendInitialOpenHotkey(wasVisible: false, didColdLaunch: false))
        XCTAssertFalse(SkydiveTrigger.shouldSendInitialOpenHotkey(wasVisible: false, didColdLaunch: true))
        XCTAssertFalse(SkydiveTrigger.shouldSendInitialOpenHotkey(wasVisible: true, didColdLaunch: false))
        XCTAssertFalse(SkydiveTrigger.shouldSendInitialOpenHotkey(wasVisible: true, didColdLaunch: true))
    }

    func testConfigV5MigrationAndVoiceMatchOverrides() throws {
        let v4JSON = """
        {
          "configVersion": 4,
          "coordinateAcrossMacs": false
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(WakeDiveConfig.self, from: v4JSON)
        XCTAssertEqual(decoded.configVersion, WakeDiveConfig.currentVersion)
        XCTAssertFalse(decoded.coordinateAcrossMacs)
        XCTAssertTrue(decoded.requireVoiceMatch)
        XCTAssertEqual(decoded.voiceMatchThreshold, 0.34, accuracy: 0.001)

        let v5Custom = """
        {
          "configVersion": 5,
          "requireVoiceMatch": false,
          "voiceMatchThreshold": 0.48
        }
        """.data(using: .utf8)!
        let custom = try JSONDecoder().decode(WakeDiveConfig.self, from: v5Custom)
        XCTAssertFalse(custom.requireVoiceMatch)
        XCTAssertEqual(custom.voiceMatchThreshold, 0.48, accuracy: 0.001)
    }

    func testKaldiFbankShapeAndCMN() {
        var pcm = [Int16](repeating: 0, count: 16_000)
        for i in 0..<pcm.count {
            let t = Double(i) / 16_000.0
            pcm[i] = Int16((sin(2 * .pi * 440 * t) + 0.5 * sin(2 * .pi * 1320 * t)) * 6000.0)
        }
        let fb = KaldiFbank.extract(pcm16: pcm, applyCMN: true)
        XCTAssertEqual(fb.frames, 100)
        XCTAssertEqual(fb.data.count, 100 * 80)
        XCTAssertTrue(fb.data.allSatisfy(\.isFinite))
        // Each mel bin should be zero-mean after CMN
        for b in [0, 19, 39, 79] {
            var sum: Float = 0
            for f in 0..<fb.frames { sum += fb.data[f * 80 + b] }
            XCTAssertEqual(sum / Float(fb.frames), 0, accuracy: 1e-4)
        }
    }

    func testSpeakerTrimSilence() {
        // Pure silence -> rejected
        let silent = [Int16](repeating: 0, count: 16_000)
        XCTAssertTrue(SpeakerVerifier.trimSilence(silent).samples.isEmpty)

        // 0.5 s silence + 0.6 s tone + 0.5 s silence -> trimmed to ~0.72 s
        var clip = [Int16](repeating: 0, count: 25_600)
        for i in 8_000..<17_600 {
            clip[i] = Int16(sin(Double(i) * 0.18) * 9000.0)
        }
        let trimmed = SpeakerVerifier.trimSilence(clip)
        XCTAssertGreaterThanOrEqual(trimmed.samples.count, 9_600)
        XCTAssertLessThanOrEqual(trimmed.samples.count, 13_000)
        XCTAssertGreaterThan(trimmed.rmsDb, -25)
    }

    func testVoiceprintCentroidPerDeviceAndPersistence() throws {
        let s1 = VoiceSample(deviceName: "MacBook", durationSeconds: 0.9, rmsDb: -22, embedding: [1, 0, 0, 0])
        let s2 = VoiceSample(deviceName: "MacBook", durationSeconds: 0.9, rmsDb: -22, embedding: [0.98, 0.2, 0, 0])
        let s3 = VoiceSample(deviceName: "MacBook", durationSeconds: 0.9, rmsDb: -22, embedding: [0.98, -0.2, 0, 0])
        let s4 = VoiceSample(deviceName: "C920", durationSeconds: 0.9, rmsDb: -24, embedding: [0, 0, 1, 0])
        let s5 = VoiceSample(deviceName: "C920", durationSeconds: 0.9, rmsDb: -24, embedding: [0, 0, 0.98, 0.2])
        let s6 = VoiceSample(deviceName: "C920", durationSeconds: 0.9, rmsDb: -24, embedding: [0, 0, 0.98, -0.2])
        let vp = Voiceprint(samples: [s1, s2, s3, s4, s5, s6])

        let probeC920 = Voiceprint.l2Normalize([0, 0, 1, 0])
        let simNoDev = vp.similarity(to: probeC920)
        let simC920 = vp.similarity(to: probeC920, preferredDevice: "C920")
        XCTAssertEqual(simNoDev.centroidScore, 0.707, accuracy: 0.02)
        XCTAssertGreaterThan(simC920.score, 0.99)

        let imposter = Voiceprint.l2Normalize([0, 1, 0, 0])
        XCTAssertEqual(vp.similarity(to: imposter).score, 0, accuracy: 0.02)

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("vp-\(UUID().uuidString)/voiceprint.json")
        defer { try? FileManager.default.removeItem(at: tmp.deletingLastPathComponent()) }
        try SpeakerVerifier.saveVoiceprintToDisk(vp, url: tmp)
        let attrs = try FileManager.default.attributesOfItem(atPath: tmp.path)
        let perms = (attrs[.posixPermissions] as? NSNumber)?.intValue
        XCTAssertEqual(perms, 0o600)
        let reloaded = SpeakerVerifier.loadVoiceprintFromDisk(url: tmp)
        XCTAssertEqual(reloaded, vp)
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

    func testFalsePositiveStoreLifecyclePermissionsAndWAV() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wakedive-fp-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = FalsePositiveStore(directory: dir)
        XCTAssertEqual(store.count(), 0)

        var pcm = [Int16](repeating: 0, count: 1_600)
        for i in 0..<pcm.count { pcm[i] = Int16(sin(Double(i) * 0.15) * 4_000.0) }
        let ts = Date(timeIntervalSince1970: 1_798_407_865)
        let event = RecentWakeEvent(
            id: "fp001",
            timestamp: ts,
            stage1Score: 0.996,
            stage1Cutoff: 0.96,
            peakRmsDb: -22.8,
            voiceMatchScore: 0.353,
            voiceMatchThreshold: 0.34,
            speechTranscript: nil,
            speechStatus: "unavailable (Dictation disabled)",
            deviceName: "HD Pro Webcam C920",
            frontmostApp: "T3 Code",
            outcome: "Skydive switched to voice mode",
            pcm16: pcm
        )
        XCTAssertTrue(event.tuningHint?.contains("Voice Match barely passed") == true)

        let saved = try store.save(
            event: event,
            category: .myVoice,
            note: "said sky drive",
            saveAudio: true,
            appVersion: "0.5.1",
            backend: "blood",
            modelName: "hey_skydive.tflite"
        )
        XCTAssertEqual(saved.id, "fp001")
        XCTAssertFalse(saved.manual)
        XCTAssertNotNil(saved.audioFile)
        XCTAssertEqual(saved.audioDurationSeconds ?? 0, 0.1, accuracy: 0.001)

        // Verify strict directory (0700) and file (0600) permissions + readable WAV.
        let fm = FileManager.default
        XCTAssertEqual((try fm.attributesOfItem(atPath: dir.path)[.posixPermissions] as? NSNumber)?.intValue, 0o700)
        XCTAssertEqual((try fm.attributesOfItem(atPath: store.reportsFileURL.path)[.posixPermissions] as? NSNumber)?.intValue, 0o600)
        let wavURL = try XCTUnwrap(store.audioURL(for: saved))
        XCTAssertEqual((try fm.attributesOfItem(atPath: wavURL.path)[.posixPermissions] as? NSNumber)?.intValue, 0o600)
        let audioFile = try AVAudioFile(forReading: wavURL)
        XCTAssertEqual(audioFile.fileFormat.sampleRate, 16_000)
        XCTAssertEqual(audioFile.fileFormat.channelCount, 1)
        XCTAssertEqual(audioFile.length, 1_600)

        // Updating the same ID without audio removes the old WAV cleanly.
        let updated = try store.save(
            event: event,
            category: .media,
            note: "actually video",
            saveAudio: false,
            appVersion: "0.5.1",
            backend: "blood",
            modelName: "hey_skydive.tflite"
        )
        XCTAssertNil(updated.audioFile)
        XCTAssertFalse(fm.fileExists(atPath: wavURL.path))
        XCTAssertEqual(store.count(), 1)

        // Manual entry + summary formatting.
        let manual = try store.save(
            event: nil,
            category: .otherPerson,
            note: "earlier false positive",
            saveAudio: true,
            appVersion: "0.5.1",
            backend: "blood",
            modelName: "hey_skydive.tflite"
        )
        XCTAssertTrue(manual.manual)
        XCTAssertNil(manual.audioFile)
        let loaded = store.loadReports()
        XCTAssertEqual(loaded.count, 2)
        let md = FalsePositiveStore.formatSummaryMarkdown(loaded)
        XCTAssertTrue(md.contains("wake 0.996"))
        XCTAssertTrue(md.contains("voice 0.353"))
        XCTAssertTrue(md.contains("earlier false positive"))
        XCTAssertFalse(md.contains(dir.path))

        // Delete removes report and cleans up reports.jsonl when empty.
        try store.delete(id: "fp001")
        XCTAssertEqual(store.count(), 1)
        try store.delete(id: manual.id)
        XCTAssertEqual(store.count(), 0)
        XCTAssertFalse(fm.fileExists(atPath: store.reportsFileURL.path))

        // Path traversal is refused in audioURL.
        let bogus = FalsePositiveReport(
            id: "x",
            timestamp: ts,
            manual: true,
            appVersion: "0.5.1",
            backend: "blood",
            modelName: "m",
            audioFile: "../escape.wav"
        )
        XCTAssertNil(store.audioURL(for: bogus))

        // zeroSamples overwrites in-place.
        FalsePositiveStore.zeroSamples(&pcm)
        XCTAssertTrue(pcm.allSatisfy { $0 == 0 })
    }
}
