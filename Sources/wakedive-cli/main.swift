import AVFoundation
import AppKit
import Foundation
import WakeDiveCore

func loadWAVAsPCM16_16k(url: URL) throws -> [Int16] {
    let file = try AVAudioFile(forReading: url)
    let targetFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    let srcFmt = file.processingFormat
    let frameCount = AVAudioFrameCount(file.length)
    guard let srcBuf = AVAudioPCMBuffer(pcmFormat: srcFmt, frameCapacity: frameCount) else {
        throw NSError(domain: "wakedive-cli", code: 1, userInfo: [NSLocalizedDescriptionKey: "alloc failed"])
    }
    try file.read(into: srcBuf)

    let outCap = AVAudioFrameCount(Double(frameCount) * (16000.0 / srcFmt.sampleRate)) + 1024
    guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: outCap),
          let converter = AVAudioConverter(from: srcFmt, to: targetFmt) else {
        throw NSError(domain: "wakedive-cli", code: 2, userInfo: [NSLocalizedDescriptionKey: "converter failed"])
    }
    var done = false
    var err: NSError?
    _ = converter.convert(to: outBuf, error: &err) { _, status in
        if done {
            status.pointee = .endOfStream
            return nil
        }
        done = true
        status.pointee = .haveData
        return srcBuf
    }
    if let err { throw err }
    let n = Int(outBuf.frameLength)
    guard let ptr = outBuf.int16ChannelData?[0] else { return [] }
    return Array(UnsafeBufferPointer(start: ptr, count: n))
}

func usage() {
    let text = """
    wakedive-cli — offline test & benchmark tool for WakeDiveCore

    Usage:
      wakedive-cli score --model <manifest.json> [--cutoff <float>] [--pad-ms <int>] <wav1> [wav2 ...]
      wakedive-cli bench --model <manifest.json> [--seconds <int>] [--chunk-frames <1..16000>] [--frontend-only]
      wakedive-cli devices
      wakedive-cli bench-mic --model <manifest.json> [--seconds <int>] [--buffer <frames>] [--no-gate]
      wakedive-cli trigger-status
      wakedive-cli inspect-skydive
      wakedive-cli probe-peers
      wakedive-cli voice-fetch
      wakedive-cli voice-embed [--speaker-model <path>] [--no-trim] <wav>
      wakedive-cli voice-compare [--speaker-model <path>] [--threshold <float>] <enroll.wav> ... -- <test.wav> ...
      wakedive-cli fbank-dump <wav> <out.f32>
      wakedive-cli false-positives [--json] [--dir <path>]
    """
    FileHandle.standardError.write(Data(text.utf8))
}

let args = Array(CommandLine.arguments.dropFirst())
guard let cmd = args.first else {
    usage()
    exit(2)
}

func flagValue(_ name: String) -> String? {
    guard let idx = args.firstIndex(of: name), idx + 1 < args.count else { return nil }
    return args[idx + 1]
}

func hasFlag(_ name: String) -> Bool {
    args.contains(name)
}

func positionalArgs(skipFlags: Set<String>, boolFlags: Set<String>) -> [String] {
    var out: [String] = []
    var i = 1
    while i < args.count {
        let a = args[i]
        if skipFlags.contains(a) {
            i += 2
            continue
        }
        if boolFlags.contains(a) {
            i += 1
            continue
        }
        out.append(a)
        i += 1
    }
    return out
}

do {
    let modelURL: URL? = flagValue("--model").map { URL(fileURLWithPath: $0) }
        ?? MicroWakeWordEngine.resolveDefaultManifestURL()

    switch cmd {
    case "devices":
        for d in AudioCapture.listInputDevices() {
            print(String(format: "[%@] %@ | %.0f Hz | default=%@ | uid=%@", d.badge, d.name, d.sampleRate, d.isDefault ? "yes" : "no", d.uid))
        }

    case "trigger-status":
        print("Accessibility trusted:", SkydiveTrigger.isAccessibilityTrusted(prompt: false))
        print("Speech authorized:", SpeechVerifier.isAuthorized, "supportsOnDevice:", SpeechVerifier.supportsOnDevice)
        print("Display:", DisplayMonitor.snapshot().summary)
        if let idle = SystemIdle.secondsSinceLastInput() {
            print(String(format: "Idle: %.1fs (%.1f min)", idle, idle / 60.0))
        } else {
            print("Idle: unavailable")
        }
        print("Skydive mic active:", CoreAudioMonitor.isSkydiveListening())
        let active = CoreAudioMonitor.snapshotActiveInputProcesses(excludingPID: getpid())
        print("Other active mic processes:", active.map(\.bundleID).sorted())

    case "probe-peers":
        let coord = PeerCoordinator(ephemeral: true)
        coord.start()
        let sem = DispatchSemaphore(value: 0)
        Task {
            let found = await coord.probeOnce(waitSeconds: 0.5)
            print("Responding LAN peers (\(found.count)):")
            for p in found {
                print(String(format: "  %@ | idle=%.1fs | display=%@ | skydive=%@ | claimed=%@ | verifying=%@",
                             String(p.deviceID.prefix(8)), p.idleSeconds, p.displayAvailable ? "on" : "off",
                             p.skydiveListening ? "yes" : "no", p.recentlyClaimed ? "yes" : "no",
                             p.currentlyVerifying ? "yes" : "no"))
            }
            coord.stop()
            sem.signal()
        }
        sem.wait()

    case "voice-fetch":
        let verifier = SpeakerVerifier()
        let sem = DispatchSemaphore(value: 0)
        var exitCode: Int32 = 0
        Task {
            do {
                let url = try await verifier.downloadAndInstallModel { frac, msg in
                    fputs(String(format: "\r[%3d%%] %-40s", Int(frac * 100), (msg as NSString).utf8String!), stderr)
                }
                fputs("\n", stderr)
                print("Installed Voice Match model: \(url.path)")
            } catch {
                fputs("\nError: \(error.localizedDescription)\n", stderr)
                exitCode = 1
            }
            sem.signal()
        }
        sem.wait()
        if exitCode != 0 { exit(exitCode) }

    case "voice-embed":
        let spkURL = flagValue("--speaker-model").map { URL(fileURLWithPath: $0) }
        let noTrim = hasFlag("--no-trim")
        let files = positionalArgs(skipFlags: ["--speaker-model"], boolFlags: ["--no-trim"])
        guard let path = files.first else { usage(); exit(2) }
        let pcm = try loadWAVAsPCM16_16k(url: URL(fileURLWithPath: path))
        let verifier = SpeakerVerifier(modelURL: spkURL)
        let sem = DispatchSemaphore(value: 0)
        var errOut: Error?
        Task {
            do {
                let t0 = CFAbsoluteTimeGetCurrent()
                let res = try await verifier.embed(pcm16: pcm, trim: !noTrim)
                let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let head = res.embedding.prefix(6).map { String(format: "%.5f", $0) }.joined(separator: ", ")
                print(String(format: "dim=%d voiced=%d (%.2fs) rms=%.1f dBFS time=%.1f ms emb0=[%@]",
                             res.embedding.count, res.voicedSamples, Double(res.voicedSamples) / 16000.0,
                             res.rmsDb, ms, head))
                if let outPath = files.dropFirst().first {
                    let data = res.embedding.withUnsafeBufferPointer { Data(buffer: $0) }
                    try data.write(to: URL(fileURLWithPath: outPath))
                }
            } catch {
                errOut = error
            }
            sem.signal()
        }
        sem.wait()
        if let errOut { throw errOut }

    case "voice-compare":
        let spkURL = flagValue("--speaker-model").map { URL(fileURLWithPath: $0) }
        let thr = flagValue("--threshold").flatMap(Float.init) ?? SpeakerVerifier.defaultThreshold
        let rest = positionalArgs(skipFlags: ["--speaker-model", "--threshold"], boolFlags: [])
        guard let sep = rest.firstIndex(of: "--"), sep > 0, sep + 1 < rest.count else {
            fputs("Usage: wakedive-cli voice-compare <enroll1.wav> ... -- <test1.wav> ...\n", stderr)
            exit(2)
        }
        let enrollPaths = Array(rest[..<sep])
        let testPaths = Array(rest[(sep + 1)...])
        let verifier = SpeakerVerifier(modelURL: spkURL)
        let sem = DispatchSemaphore(value: 0)
        var errOut: Error?
        Task {
            do {
                var samples: [VoiceSample] = []
                for p in enrollPaths {
                    let pcm = try loadWAVAsPCM16_16k(url: URL(fileURLWithPath: p))
                    let r = try await verifier.embed(pcm16: pcm, trim: true)
                    samples.append(VoiceSample(deviceName: "cli", durationSeconds: Double(r.voicedSamples) / 16000.0, rmsDb: r.rmsDb, embedding: r.embedding))
                }
                let vp = Voiceprint(samples: samples)
                print(String(format: "Enrolled %d clip(s) | threshold=%.2f", samples.count, thr))
                for p in testPaths {
                    let pcm = try loadWAVAsPCM16_16k(url: URL(fileURLWithPath: p))
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let r = try await verifier.embed(pcm16: pcm, trim: true)
                    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                    let sim = vp.similarity(to: r.embedding)
                    print(String(format: "%@ | sim=%.3f (max=%.3f) | %.1f ms | %@",
                                 sim.score >= thr ? "PASS" : "FAIL", sim.score, sim.maxSampleScore, ms, (p as NSString).lastPathComponent))
                }
            } catch {
                errOut = error
            }
            sem.signal()
        }
        sem.wait()
        if let errOut { throw errOut }

    case "fbank-dump":
        let files = positionalArgs(skipFlags: [], boolFlags: [])
        guard files.count == 2 else { usage(); exit(2) }
        let pcm = try loadWAVAsPCM16_16k(url: URL(fileURLWithPath: files[0]))
        let fb = KaldiFbank.extract(pcm16: pcm, applyCMN: true)
        let data = fb.data.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: URL(fileURLWithPath: files[1]))
        print("frames=\(fb.frames) bins=\(KaldiFbank.numBins) bytes=\(data.count)")

    case "false-positives":
        let asJSON = hasFlag("--json")
        let dirURL = flagValue("--dir").map { URL(fileURLWithPath: $0, isDirectory: true) } ?? FalsePositiveStore.defaultDirectory
        let store = FalsePositiveStore(directory: dirURL)
        let reports = store.loadReports()
        if asJSON {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            enc.dateEncodingStrategy = .iso8601
            let data = try enc.encode(reports)
            print(String(data: data, encoding: .utf8) ?? "[]")
        } else {
            print(FalsePositiveStore.formatSummaryMarkdown(reports))
        }

    case "inspect-skydive":
        print("Accessibility trusted:", SkydiveTrigger.isAccessibilityTrusted(prompt: false))
        print("launcherInput:", SkydiveTrigger.readLauncherInput() ?? "nil")
        print("frontmost:", NSWorkspace.shared.frontmostApplication?.bundleIdentifier ?? "nil")
        print("micActive:", CoreAudioMonitor.isSkydiveListening())
        if let app = SkydiveTrigger.runningSkydiveApp() {
            let pid = app.processIdentifier
            print("Skydive PID:", pid, "isActive:", app.isActive)
            let wins = SkydiveTrigger.visibleWindows(pid: pid)
            print("Visible windows (\(wins.count)):")
            for w in wins { print("  \(w.description)") }
            if SkydiveTrigger.isAccessibilityTrusted(prompt: false) {
                let btns = SkydiveTrigger.inspectAXButtons(pid: pid)
                print("AX buttons (\(btns.count)):")
                for b in btns { print("  \(b.summary)") }
            }
        } else {
            print("Skydive not running")
        }

    case "score":
        guard let modelURL else {
            fputs("Error: pass --model <manifest.json>\n", stderr)
            exit(1)
        }
        let cutoff = flagValue("--cutoff").flatMap(Float.init)
        let padMs = flagValue("--pad-ms").flatMap(Int.init) ?? 600
        let useGate = hasFlag("--gate")
        let files = positionalArgs(skipFlags: ["--model", "--cutoff", "--pad-ms"], boolFlags: ["--gate"])
        guard !files.isEmpty else { usage(); exit(2) }

        let engine = try MicroWakeWordEngine(manifestURL: modelURL)
        let gate = EnergyGate()
        let pad = [Int16](repeating: 0, count: padMs * 16)
        let lead = [Int16](repeating: 0, count: 400 * 16)
        let effCutoff = cutoff ?? engine.defaultCutoff
        print("Model: \(engine.manifest.wakeWord) (\(engine.modelURL.lastPathComponent)) backend=\(engine.backendName) stride=\(engine.stride) win=\(engine.slidingWindowSize) cutoff=\(effCutoff)")

        for path in files {
            engine.reset()
            gate.reset()
            var pcm = try loadWAVAsPCM16_16k(url: URL(fileURLWithPath: path))
            pcm = lead + pcm + pad
            var maxMean: Float = 0
            var maxRaw: Float = 0
            var triggered = false
            var chunkStart = 0
            let chunkSize = 1365 // ~85.3ms, matching 4096 @ 48 kHz
            pcm.withUnsafeBufferPointer { buf in
                while chunkStart < buf.count {
                    let len = min(chunkSize, buf.count - chunkStart)
                    let slice = UnsafeBufferPointer(start: buf.baseAddress! + chunkStart, count: len)
                    var runInf = true
                    var didJustOpen = false
                    if useGate {
                        let g = gate.evaluate(samples: slice, floorDb: -58, marginDb: 4.5, hangoverSeconds: 2.0)
                        runInf = g.runInference
                        didJustOpen = g.didJustOpen
                        if g.resetModel { engine.reset(keepFrontendWarm: false) }
                    }
                    if useGate && didJustOpen && chunkStart > 0 {
                        let preLen = min(chunkStart, 13_600)
                        let preStart = chunkStart - preLen
                        let warm = min(preLen, 8_000)
                        engine.reset(keepFrontendWarm: false)
                        if warm > 0 {
                            _ = engine.process(samples: UnsafeBufferPointer(start: buf.baseAddress! + preStart, count: warm), cutoff: effCutoff, runInference: false)
                        }
                        if preLen > warm {
                            let pr = engine.process(samples: UnsafeBufferPointer(start: buf.baseAddress! + preStart + warm, count: preLen - warm), cutoff: effCutoff, runInference: true)
                            if pr.maxMeanProbability > maxMean { maxMean = pr.maxMeanProbability }
                            if pr.triggered { triggered = true }
                        }
                    }
                    if runInf {
                        let res = engine.process(samples: slice, cutoff: effCutoff, runInference: true)
                        if res.maxMeanProbability > maxMean { maxMean = res.maxMeanProbability }
                        if res.lastRawProbability > maxRaw { maxRaw = res.lastRawProbability }
                        if res.triggered { triggered = true }
                    }
                    chunkStart += len
                }
            }
            print(String(format: "%@ | max_mean=%.4f | max_raw=%.4f | %@", triggered ? "HIT " : "MISS", maxMean, maxRaw, (path as NSString).lastPathComponent))
        }

    case "bench":
        guard let modelURL else {
            fputs("Error: pass --model <manifest.json>\n", stderr)
            exit(1)
        }
        let seconds = flagValue("--seconds").flatMap(Int.init) ?? 300
        let frames = flagValue("--chunk-frames").flatMap(Int.init) ?? 16000
        guard (1...16000).contains(frames), (1...86400).contains(seconds) else {
            fputs("Expected 1...16000 frames and 1...86400 seconds.\n", stderr)
            exit(1)
        }
        let frontendOnly = hasFlag("--frontend-only")
        let engine = try MicroWakeWordEngine(manifestURL: modelURL)
        // Generate 1 second of pseudo-random speech-level noise
        var oneSec = [Int16](repeating: 0, count: 16000)
        var state: UInt32 = 0x12345678
        for i in 0..<16000 {
            state = state &* 1664525 &+ 1013904223
            oneSec[i] = Int16(truncatingIfNeeded: Int32(bitPattern: state) >> 18)
        }
        // Warmup
        for _ in 0..<5 {
            oneSec.withUnsafeBufferPointer { _ = engine.process(samples: $0) }
        }
        // Use a doubled period so callbacks that straddle the second
        // boundary receive contiguous, identical PCM without a timed copy.
        let period = oneSec + oneSec
        var totalInf = 0
        let start = DispatchTime.now().uptimeNanoseconds
        period.withUnsafeBufferPointer { buf in
            let end = seconds * 16000
            for pos in stride(from: 0, to: end, by: frames) {
                let chunk = UnsafeBufferPointer(start: buf.baseAddress! + pos % 16000, count: min(frames, end - pos))
                totalInf += engine.process(samples: chunk, runInference: !frontendOnly).inferencesRun
            }
        }
        let dt = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9
        let rtf = dt / Double(seconds)
        let mode = frontendOnly ? "frontend-only" : engine.backendName
        print(String(format: "Processed %ds audio (%d inferences) in %.6fs | RTF=%.8f | backend=%@ | frames=%d", seconds, totalInf, dt, rtf, mode, frames))

    case "bench-mic":
        guard let modelURL else {
            fputs("Error: pass --model <manifest.json>\n", stderr)
            exit(1)
        }
        let seconds = flagValue("--seconds").flatMap(Double.init) ?? 15.0
        let bufFrames = flagValue("--buffer").flatMap(UInt32.init) ?? 4096
        let useGate = !hasFlag("--no-gate")
        let engine = try MicroWakeWordEngine(manifestURL: modelURL)
        let gate = EnergyGate()
        let capture = AudioCapture()
        var totalInferences = 0
        var totalSamples = 0
        var maxMean: Float = 0
        var lastRms: Float = -90

        capture.onPCM16Chunk = { samples in
            totalSamples += samples.count
            var runInf = true
            if useGate {
                let g = gate.evaluate(samples: samples, floorDb: -58, marginDb: 4.5, hangoverSeconds: 2.0)
                runInf = g.runInference
                lastRms = gate.lastRmsDb
                if g.resetModel { engine.reset(keepFrontendWarm: false) }
            }
            if runInf {
                let res = engine.process(samples: samples, runInference: true)
                totalInferences += res.inferencesRun
                if res.maxMeanProbability > maxMean { maxMean = res.maxMeanProbability }
            }
        }

        let dev = try capture.start(policy: .builtInPreferred, specificUID: nil, preferredBufferFrames: bufFrames)
        let pid = getpid()
        print("PID=\(pid) | device=\(dev.name) | rate=\(dev.sampleRate) | requested_buf=\(bufFrames) | gate=\(useGate)")
        fflush(stdout)

        var ru0 = rusage()
        getrusage(RUSAGE_SELF, &ru0)
        let t0 = CFAbsoluteTimeGetCurrent()
        Thread.sleep(forTimeInterval: seconds)
        let dt = CFAbsoluteTimeGetCurrent() - t0
        var ru1 = rusage()
        getrusage(RUSAGE_SELF, &ru1)
        let stats = capture.currentStats()
        capture.stop()

        let userS = Double(ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) + Double(ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec) / 1e6
        let sysS = Double(ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) + Double(ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec) / 1e6
        let cpuPct = (userS + sysS) / dt * 100.0
        let rssMB = Double(ru1.ru_maxrss) / (1024.0 * 1024.0)
        let hz = Double(stats?.callbackCount ?? 0) / dt
        print(String(format: "Elapsed=%.2fs | CPU=%.2f%% (user=%.3fs sys=%.3fs) | RSS=%.1f MB | IOProcs=%.1f Hz (actual_buf=%u last=%u dropped=%llu) | pcm16=%d | inferences=%d | rms=%.1f dB | floor=%.1f dB | max_prob=%.3f | backend=%@",
                     dt, cpuPct, userS, sysS, rssMB, hz, stats?.actualBufferFrames ?? 0, stats?.lastFrameCount ?? 0, stats?.droppedSamples ?? 0, totalSamples, totalInferences, lastRms, gate.noiseFloorDb, maxMean, engine.backendName))

    default:
        usage()
        exit(2)
    }
} catch {
    fputs("Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
