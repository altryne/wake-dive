import AVFoundation
import Foundation
import Speech

public enum SpeechVerificationResult: Equatable {
    case accepted(transcript: String)
    case rejected(transcript: String)
    case unavailable(reason: String)
    case timedOut
}

/// Zero-idle-power Stage-2 wake-word verifier backed by Apple's on-device `SFSpeechRecognizer`.
/// Never instantiated or invoked until Stage 1 (`microWakeWord`) fires, so idle CPU is 0.000%.
public final class SpeechVerifier {
    private let locale = Locale(identifier: "en-US")
    private var recognizer: SFSpeechRecognizer?

    public init() {}

    public static var authorizationStatus: SFSpeechRecognizerAuthorizationStatus {
        SFSpeechRecognizer.authorizationStatus()
    }

    public static var isAuthorized: Bool {
        authorizationStatus == .authorized
    }

    public static var supportsOnDevice: Bool {
        SFSpeechRecognizer(locale: Locale(identifier: "en-US"))?.supportsOnDeviceRecognition == true
    }

    public static func requestAuthorization(completion: @escaping (Bool) -> Void) {
        SFSpeechRecognizer.requestAuthorization { status in
            DispatchQueue.main.async {
                completion(status == .authorized)
            }
        }
    }

    /// Runs on-device speech recognition against a 16 kHz mono Int16 rolling buffer snapshot.
    public func verify(
        pcm16: [Int16],
        targetPhrase: String,
        timeoutSeconds: Double = 1.4
    ) async -> SpeechVerificationResult {
        guard Self.isAuthorized else {
            return .unavailable(reason: "Speech Recognition permission not granted")
        }
        guard !pcm16.isEmpty else {
            return .rejected(transcript: "")
        }

        let rec: SFSpeechRecognizer
        if let existing = recognizer {
            rec = existing
        } else if let created = SFSpeechRecognizer(locale: locale) {
            recognizer = created
            rec = created
        } else {
            return .unavailable(reason: "SFSpeechRecognizer unavailable for en-US")
        }

        guard rec.isAvailable, rec.supportsOnDeviceRecognition else {
            return .unavailable(reason: "On-device en-US speech model unavailable")
        }

        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false) else {
            return .unavailable(reason: "Failed to build audio format")
        }
        // Keep only the trailing 1.6 s ("Hey Skydive" + tail) plus 0.25 s silence so
        // on-device ASR finishes faster without scanning older conversational audio.
        let maxTailSamples = 25_600
        let slice = pcm16.count > maxTailSamples ? Array(pcm16.suffix(maxTailSamples)) : pcm16
        let padSamples = 4000
        let total = slice.count + padSamples
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(total)),
              let dst = buffer.floatChannelData?[0] else {
            return .unavailable(reason: "Failed to allocate PCM buffer")
        }
        buffer.frameLength = AVAudioFrameCount(total)
        let scale: Float = 1.0 / 32768.0
        for i in 0..<slice.count {
            dst[i] = Float(slice[i]) * scale
        }
        for i in slice.count..<total {
            dst[i] = 0
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.taskHint = .confirmation
        request.addsPunctuation = false
        request.contextualStrings = [
            targetPhrase,
            "Hey Skydive",
            "Hey sky dive",
            "Skydive",
            "sky dive",
        ]
        request.append(buffer)
        request.endAudio()

        return await withCheckedContinuation { cont in
            let lock = NSLock()
            var finished = false
            var task: SFSpeechRecognitionTask?
            var latestTranscript = ""

            func finish(_ result: SpeechVerificationResult) {
                lock.lock()
                if finished {
                    lock.unlock()
                    return
                }
                finished = true
                let t = task
                task = nil
                lock.unlock()
                t?.cancel()
                cont.resume(returning: result)
            }

            let timeoutWork = DispatchWorkItem {
                lock.lock()
                let snap = latestTranscript
                lock.unlock()
                if Self.matchesWakePhrase(snap, target: targetPhrase) {
                    finish(.accepted(transcript: snap))
                } else if !snap.isEmpty {
                    finish(.rejected(transcript: snap))
                } else {
                    finish(.timedOut)
                }
            }
            DispatchQueue.global(qos: .utility).asyncAfter(
                deadline: .now() + max(0.5, timeoutSeconds),
                execute: timeoutWork
            )

            let createdTask = rec.recognitionTask(with: request) { result, error in
                if let result {
                    let best = result.bestTranscription.formattedString
                    lock.lock()
                    latestTranscript = best
                    lock.unlock()

                    for candidate in result.transcriptions.prefix(4) {
                        let txt = candidate.formattedString
                        if Self.matchesWakePhrase(txt, target: targetPhrase) {
                            timeoutWork.cancel()
                            finish(.accepted(transcript: txt))
                            return
                        }
                    }
                    if result.isFinal {
                        timeoutWork.cancel()
                        finish(.rejected(transcript: best))
                        return
                    }
                }
                if let error {
                    timeoutWork.cancel()
                    let ns = error as NSError
                    // Empty-speech error codes from Apple Speech (203/216/1110 = no speech detected)
                    if ns.code == 1110 || ns.code == 203 || ns.code == 216 {
                        finish(.rejected(transcript: ""))
                    } else {
                        finish(.unavailable(reason: error.localizedDescription))
                    }
                }
            }

            lock.lock()
            if finished {
                lock.unlock()
                createdTask.cancel()
            } else {
                task = createdTask
                lock.unlock()
            }
        }
    }

    public static func matchesWakePhrase(_ raw: String, target: String) -> Bool {
        let norm = normalize(raw)
        guard !norm.isEmpty else { return false }
        let targetNorm = normalize(target)

        if targetNorm.contains("skydive") || targetNorm.contains("sky dive") {
            // Require a wake-like prefix (or standalone "skydive") so casual mentions like
            // "let's open skydive later" or "this kind of" / "hey spider" are rejected.
            let pattern = #"(?:^sky\s*div(?:e|er)?$|\b(?:hey|hay|hi|he|a|eh|they|say|okay|ok|pay|may|way)\s+sky\s*div(?:e|es|ed|er)?\b)"#
            return norm.range(of: pattern, options: .regularExpression) != nil
        }

        guard !targetNorm.isEmpty else { return false }
        return norm.contains(targetNorm)
    }

    private static func normalize(_ text: String) -> String {
        let lowered = text.lowercased()
        let cleaned = lowered.unicodeScalars.map { CharacterSet.alphanumerics.contains($0) ? Character($0) : " " }
        return String(cleaned)
            .split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
    }
}
