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
        let dylib = root.appendingPathComponent("Vendor/lib/libtensorflowlite_c.dylib")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: manifest.path), "Model manifest missing")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: dylib.path), "TFLite dylib not fetched")

        let engine = try MicroWakeWordEngine(manifestURL: manifest, dylibURL: dylib, numThreads: 1)
        XCTAssertEqual(engine.manifest.wakeWord, "Hey Skydive")
        XCTAssertEqual(engine.info.feature_size, 40)

        let oneSecSilence = [Int16](repeating: 0, count: 16000)
        for _ in 0..<5 {
            let res = oneSecSilence.withUnsafeBufferPointer { engine.process(samples: $0) }
            XCTAssertFalse(res.triggered)
            XCTAssertLessThan(res.maxMeanProbability, 0.2)
        }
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
        XCTAssertFalse(decoded.energyGateEnabled)
        // Preserves user preferences
        XCTAssertTrue(decoded.playTriggerChime)
        XCTAssertEqual(decoded.bufferFrames, 2048)
    }
}
