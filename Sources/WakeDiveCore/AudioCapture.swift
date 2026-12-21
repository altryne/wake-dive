import Accelerate
import AVFoundation
import AudioToolbox
import CMicroFrontend
import CoreAudio
import Foundation

public struct AudioInputDevice: Identifiable, Hashable {
    public let id: AudioDeviceID
    public let uid: String
    public let name: String
    public let transportType: UInt32
    public let sampleRate: Double
    public let isDefault: Bool

    public var isBuiltIn: Bool {
        transportType == kAudioDeviceTransportTypeBuiltIn
    }

    public var isBluetooth: Bool {
        transportType == kAudioDeviceTransportTypeBluetooth ||
        transportType == kAudioDeviceTransportTypeBluetoothLE
    }

    public var isVirtual: Bool {
        transportType == kAudioDeviceTransportTypeVirtual ||
        transportType == kAudioDeviceTransportTypeAggregate
    }

    public var badge: String {
        if isBuiltIn { return "Built-in" }
        if isBluetooth { return "Bluetooth" }
        if isVirtual { return "Virtual" }
        return "External"
    }
}

public enum AudioCaptureError: Error, LocalizedError {
    case noInputDevice
    case coreAudio(String, OSStatus)
    case converterInitFailed

    public var errorDescription: String? {
        switch self {
        case .noInputDevice: return "No microphone input device available."
        case .coreAudio(let step, let st): return "CoreAudio \(step) failed (OSStatus \(st))."
        case .converterInitFailed: return "Failed to initialize audio resampler."
        }
    }
}

/// Real-time AUHAL callback context (no Swift allocations, ARC, or locks on audio thread).
private final class RenderContext {
    let unit: AudioComponentInstance
    let ring: OpaquePointer
    let source: DispatchSourceUserDataAdd
    let floatBuf: UnsafeMutablePointer<Float>
    let int16Buf: UnsafeMutablePointer<Int16>
    let maxFrames: UInt32
    let channels: UInt32
    var callbackCount: UInt64 = 0
    var lastFrameCount: UInt32 = 0
    var droppedSamples: UInt64 = 0

    init(unit: AudioComponentInstance, ring: OpaquePointer, source: DispatchSourceUserDataAdd, maxFrames: UInt32, channels: UInt32) {
        self.unit = unit
        self.ring = ring
        self.source = source
        self.maxFrames = maxFrames
        self.channels = max(1, channels)
        self.floatBuf = .allocate(capacity: Int(maxFrames * self.channels))
        self.int16Buf = .allocate(capacity: Int(maxFrames))
    }

    deinit {
        floatBuf.deallocate()
        int16Buf.deallocate()
    }
}

private func auhalInputCallback(
    inRefCon: UnsafeMutableRawPointer,
    ioActionFlags: UnsafeMutablePointer<AudioUnitRenderActionFlags>,
    inTimeStamp: UnsafePointer<AudioTimeStamp>,
    inBusNumber: UInt32,
    inNumberFrames: UInt32,
    ioData: UnsafeMutablePointer<AudioBufferList>?
) -> OSStatus {
    let ctx = Unmanaged<RenderContext>.fromOpaque(inRefCon).takeUnretainedValue()
    guard inNumberFrames > 0, inNumberFrames <= ctx.maxFrames else {
        return noErr
    }

    var bufferList = AudioBufferList(
        mNumberBuffers: 1,
        mBuffers: AudioBuffer(
            mNumberChannels: ctx.channels,
            mDataByteSize: inNumberFrames * ctx.channels * UInt32(MemoryLayout<Float>.size),
            mData: UnsafeMutableRawPointer(ctx.floatBuf)
        )
    )

    let status = AudioUnitRender(ctx.unit, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, &bufferList)
    if status != noErr {
        return status
    }

    let n = Int(inNumberFrames)
    let stride = Int(ctx.channels)
    let src = ctx.floatBuf
    let dst = ctx.int16Buf
    for i in 0..<n {
        let s = src[i * stride] * 32767.0
        if s >= 32767.0 {
            dst[i] = Int16.max
        } else if s <= -32768.0 {
            dst[i] = Int16.min
        } else {
            dst[i] = Int16(s)
        }
    }

    let written = wd_ring_write(ctx.ring, dst, inNumberFrames)
    if written < inNumberFrames {
        ctx.droppedSamples &+= UInt64(inNumberFrames - written)
    }
    ctx.callbackCount &+= 1
    ctx.lastFrameCount = inNumberFrames
    ctx.source.add(data: 1)
    return noErr
}

/// Ultra-low-power AUHAL microphone capture delivering 16 kHz mono Int16 chunks
/// on a single `.utility` QoS serial queue (Apple Silicon E-cores).
public final class AudioCapture {
    public struct Stats {
        public let deviceName: String
        public let sampleRate: Double
        public let requestedBufferFrames: UInt32
        public let actualBufferFrames: UInt32
        public let callbackCount: UInt64
        public let lastFrameCount: UInt32
        public let droppedSamples: UInt64
    }

    private let controlQueue = DispatchQueue(label: "com.altryne.wakedive.audio-control", qos: .utility)
    public let processingQueue = DispatchQueue(label: "com.altryne.wakedive.audio-process", qos: .utility)

    private var unit: AudioComponentInstance?
    private var ring: OpaquePointer?
    private var source: DispatchSourceUserDataAdd?
    private var renderContext: RenderContext?
    private var activeDeviceID: AudioDeviceID = 0
    private var activeDeviceName: String = ""
    private var activeSampleRate: Double = 48000
    private var requestedBufferFrames: UInt32 = 4096
    private var actualBufferFrames: UInt32 = 512

    // Pre-allocated consumer scratch
    private var rawDrainBuf = [Int16](repeating: 0, count: 16384)
    private var pcm16OutBuf = [Int16](repeating: 0, count: 8192)

    // Stateful 23-tap anti-aliasing FIR filter for exact 48 kHz -> 16 kHz (3:1) decimation.
    // Hamming-windowed sinc with fc = 0.155 * fs (~7.44 kHz at 48 kHz): -0.5 dB @ 5 kHz,
    // -1.7 dB @ 6 kHz, -4.3 dB @ 7 kHz, -55.6 dB @ 12 kHz (preserves crisp s/k sibilants).
    private static let fir48to16: [Float] = [
        -0.002227, -0.000972,  0.003323,  0.009499,  0.008091, -0.010739,
        -0.038141, -0.039900,  0.019507,  0.137428,  0.258843,  0.310576,
         0.258843,  0.137428,  0.019507, -0.039900, -0.038141, -0.010739,
         0.008091,  0.009499,  0.003323, -0.000972, -0.002227,
    ]
    // Normalized exact weights computed once
    private static let fir48to16Norm: [Float] = {
        let s = fir48to16.reduce(0, +)
        return fir48to16.map { $0 / s }
    }()
    private var decimBuf = [Float](repeating: 0, count: 32768)
    private var decimOutF = [Float](repeating: 0, count: 16384)
    private var decimCount: Int = 0

    // Fallback AVAudioConverter for non-16k / non-48k sample rates (e.g. 44.1 / 96 kHz)
    private var converter: AVAudioConverter?
    private var convInFormat: AVAudioFormat?
    private var convOutFormat: AVAudioFormat?
    private var convInBuf: AVAudioPCMBuffer?
    private var convOutBuf: AVAudioPCMBuffer?

    // Hardware device-change notifications
    private var devicesListener: AudioObjectPropertyListenerBlock?
    private var defaultListener: AudioObjectPropertyListenerBlock?
    private var sampleRateListener: AudioObjectPropertyListenerBlock?
    private var observedRateDevice: AudioDeviceID = 0

    public var onPCM16Chunk: ((UnsafeBufferPointer<Int16>) -> Void)?
    public var onRouteChanged: (() -> Void)?

    public init() {}

    deinit {
        stop()
        removeHardwareListeners()
    }

    public func installHardwareListeners() {
        controlQueue.async { [weak self] in
            self?.installHardwareListenersLocked()
        }
    }

    public func removeHardwareListeners() {
        controlQueue.sync {
            removeHardwareListenersLocked()
        }
    }

    public func start(policy: InputDevicePolicy, specificUID: String?, preferredBufferFrames: UInt32 = 4096) throws -> AudioInputDevice {
        try controlQueue.sync {
            try startLocked(policy: policy, specificUID: specificUID, preferredBufferFrames: preferredBufferFrames)
        }
    }

    public func stop() {
        controlQueue.sync {
            stopLocked()
        }
    }

    public func currentStats() -> Stats? {
        controlQueue.sync {
            guard unit != nil else { return nil }
            return Stats(
                deviceName: activeDeviceName,
                sampleRate: activeSampleRate,
                requestedBufferFrames: requestedBufferFrames,
                actualBufferFrames: actualBufferFrames,
                callbackCount: renderContext?.callbackCount ?? 0,
                lastFrameCount: renderContext?.lastFrameCount ?? 0,
                droppedSamples: renderContext?.droppedSamples ?? 0
            )
        }
    }

    private func startLocked(policy: InputDevicePolicy, specificUID: String?, preferredBufferFrames: UInt32) throws -> AudioInputDevice {
        stopLocked()

        guard let device = Self.resolveDevice(policy: policy, specificUID: specificUID) else {
            throw AudioCaptureError.noInputDevice
        }

        var desc = AudioComponentDescription(
            componentType: kAudioUnitType_Output,
            componentSubType: kAudioUnitSubType_HALOutput,
            componentManufacturer: kAudioUnitManufacturer_Apple,
            componentFlags: 0,
            componentFlagsMask: 0
        )
        guard let comp = AudioComponentFindNext(nil, &desc) else {
            throw AudioCaptureError.coreAudio("AudioComponentFindNext", -1)
        }
        var au: AudioComponentInstance?
        var st = AudioComponentInstanceNew(comp, &au)
        guard st == noErr, let unit = au else {
            throw AudioCaptureError.coreAudio("AudioComponentInstanceNew", st)
        }

        do {
            var enableInput: UInt32 = 1
            st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enableInput, UInt32(MemoryLayout<UInt32>.size))
            guard st == noErr else { throw AudioCaptureError.coreAudio("EnableIO input", st) }

            var disableOutput: UInt32 = 0
            st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &disableOutput, UInt32(MemoryLayout<UInt32>.size))
            guard st == noErr else { throw AudioCaptureError.coreAudio("EnableIO output", st) }

            var devID = device.id
            st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &devID, UInt32(MemoryLayout<AudioDeviceID>.size))
            guard st == noErr else { throw AudioCaptureError.coreAudio("CurrentDevice", st) }

            var hwFormat = AudioStreamBasicDescription()
            var hwSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
            st = AudioUnitGetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 1, &hwFormat, &hwSize)
            guard st == noErr else { throw AudioCaptureError.coreAudio("GetStreamFormat", st) }

            let nativeRate = hwFormat.mSampleRate > 0 ? hwFormat.mSampleRate : device.sampleRate

            // Scale buffer by sample rate so latency stays ~85 ms on both 48 kHz and 16 kHz mics
            // (instead of 256 ms on 16 kHz USB webcams), clamped to the hardware-supported range.
            let scaledFrames = Self.scaledBufferFrames(preferredAt48k: preferredBufferFrames, sampleRate: nativeRate)
            let clampedFrames = Self.clampBufferFrames(scaledFrames, for: device.id)
            var reqFrames = clampedFrames
            _ = AudioUnitSetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &reqFrames, UInt32(MemoryLayout<UInt32>.size))

            var actualFrames: UInt32 = clampedFrames
            var afSize = UInt32(MemoryLayout<UInt32>.size)
            _ = AudioUnitGetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &actualFrames, &afSize)

            let maxFrames: UInt32 = max(8192, actualFrames * 2)
            var maxFramesVar = maxFrames
            _ = AudioUnitSetProperty(unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFramesVar, UInt32(MemoryLayout<UInt32>.size))
            var clientChannels: UInt32 = 1
            var clientFormat = AudioStreamBasicDescription(
                mSampleRate: nativeRate,
                mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                mBytesPerPacket: 4,
                mFramesPerPacket: 1,
                mBytesPerFrame: 4,
                mChannelsPerFrame: 1,
                mBitsPerChannel: 32,
                mReserved: 0
            )
            st = AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &clientFormat, UInt32(MemoryLayout<AudioStreamBasicDescription>.size))
            if st != noErr && hwFormat.mChannelsPerFrame > 1 {
                clientChannels = hwFormat.mChannelsPerFrame
                clientFormat.mChannelsPerFrame = clientChannels
                clientFormat.mBytesPerFrame = 4 * clientChannels
                clientFormat.mBytesPerPacket = 4 * clientChannels
                st = AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &clientFormat, UInt32(MemoryLayout<AudioStreamBasicDescription>.size))
            }
            guard st == noErr else { throw AudioCaptureError.coreAudio("SetStreamFormat", st) }

            // Configure resampler state on processingQueue
            processingQueue.sync {
                self.activeSampleRate = nativeRate
                self.decimCount = 0
                self.configureConverterLocked(sampleRate: nativeRate)
            }

            guard let rb = wd_ring_create(65536) else {
                throw AudioCaptureError.coreAudio("wd_ring_create", -1)
            }
            let src = DispatchSource.makeUserDataAddSource(queue: processingQueue)
            src.setEventHandler { [weak self] in
                self?.drainRingBuffer()
            }
            let ctx = RenderContext(unit: unit, ring: rb, source: src, maxFrames: maxFrames, channels: clientChannels)

            var cb = AURenderCallbackStruct(
                inputProc: auhalInputCallback,
                inputProcRefCon: Unmanaged.passUnretained(ctx).toOpaque()
            )
            st = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &cb, UInt32(MemoryLayout<AURenderCallbackStruct>.size))
            guard st == noErr else {
                wd_ring_destroy(rb)
                throw AudioCaptureError.coreAudio("SetInputCallback", st)
            }

            st = AudioUnitInitialize(unit)
            guard st == noErr else {
                wd_ring_destroy(rb)
                throw AudioCaptureError.coreAudio("AudioUnitInitialize", st)
            }

            self.unit = unit
            self.ring = rb
            self.source = src
            self.renderContext = ctx
            self.activeDeviceID = device.id
            self.activeDeviceName = device.name
            self.requestedBufferFrames = clampedFrames
            self.actualBufferFrames = actualFrames

            src.resume()
            st = AudioOutputUnitStart(unit)
            guard st == noErr else {
                stopLocked()
                throw AudioCaptureError.coreAudio("AudioOutputUnitStart", st)
            }

            installSampleRateListenerLocked(for: device.id)
            return device
        } catch {
            if self.unit == nil {
                AudioComponentInstanceDispose(unit)
            }
            throw error
        }
    }

    private func stopLocked() {
        removeSampleRateListenerLocked()
        if let unit {
            AudioOutputUnitStop(unit)
            AudioUnitUninitialize(unit)
            AudioComponentInstanceDispose(unit)
            self.unit = nil
        }
        if let source {
            source.cancel()
            self.source = nil
        }
        // Drain any in-flight event handler on processingQueue before releasing ring/context
        processingQueue.sync {
            if let ring {
                wd_ring_destroy(ring)
                self.ring = nil
            }
            self.converter = nil
            self.convInBuf = nil
            self.convOutBuf = nil
            self.decimCount = 0
        }
        self.renderContext = nil
        self.activeDeviceID = 0
    }

    private func configureConverterLocked(sampleRate: Double) {
        converter = nil
        convInBuf = nil
        convOutBuf = nil
        if abs(sampleRate - 16000.0) < 0.5 || abs(sampleRate - 48000.0) < 0.5 {
            return // fast native path
        }
        guard let inFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: sampleRate, channels: 1, interleaved: true),
              let outFmt = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000.0, channels: 1, interleaved: true),
              let conv = AVAudioConverter(from: inFmt, to: outFmt) else {
            return
        }
        conv.sampleRateConverterQuality = AVAudioQuality.medium.rawValue
        self.convInFormat = inFmt
        self.convOutFormat = outFmt
        self.converter = conv
        self.convInBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: 16384)
        self.convOutBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: 8192)
    }

    private func drainRingBuffer() {
        guard let ring else { return }
        while true {
            let n = Int(rawDrainBuf.withUnsafeMutableBufferPointer { buf in
                wd_ring_read(ring, buf.baseAddress, UInt32(buf.count))
            })
            if n == 0 { break }

            if abs(activeSampleRate - 16000.0) < 0.5 {
                rawDrainBuf.withUnsafeBufferPointer { buf in
                    if let base = buf.baseAddress {
                        onPCM16Chunk?(UnsafeBufferPointer(start: base, count: n))
                    }
                }
            } else if abs(activeSampleRate - 48000.0) < 0.5 {
                decimate48to16AndEmit(count: n)
            } else {
                convertAndEmit(count: n)
            }
        }
    }

    private func decimate48to16AndEmit(count: Int) {
        let taps = Self.fir48to16Norm.count // 23
        if decimCount + count > decimBuf.count {
            decimBuf.append(contentsOf: repeatElement(0, count: decimCount + count - decimBuf.count + 4096))
        }
        rawDrainBuf.withUnsafeBufferPointer { src in
            decimBuf.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                vDSP_vflt16(s, 1, d + decimCount, 1, vDSP_Length(count))
            }
        }
        decimCount += count

        guard decimCount >= taps else { return }
        let outCount = (decimCount - taps) / 3 + 1
        if decimOutF.count < outCount {
            decimOutF = [Float](repeating: 0, count: outCount)
        }
        if pcm16OutBuf.count < outCount {
            pcm16OutBuf = [Int16](repeating: 0, count: outCount)
        }

        var lo: Float = -32768.0
        var hi: Float = 32767.0
        decimBuf.withUnsafeBufferPointer { src in
            decimOutF.withUnsafeMutableBufferPointer { tmp in
                pcm16OutBuf.withUnsafeMutableBufferPointer { out in
                    Self.fir48to16Norm.withUnsafeBufferPointer { coeffs in
                        guard let s = src.baseAddress, let t = tmp.baseAddress,
                              let o = out.baseAddress, let c = coeffs.baseAddress else { return }
                        vDSP_desamp(s, 3, c, t, vDSP_Length(outCount), vDSP_Length(taps))
                        vDSP_vclip(t, 1, &lo, &hi, t, 1, vDSP_Length(outCount))
                        vDSP_vfixr16(t, 1, o, 1, vDSP_Length(outCount))
                    }
                }
            }
        }

        let consumed = outCount * 3
        let rem = decimCount - consumed
        if rem > 0 {
            decimBuf.withUnsafeMutableBufferPointer { buf in
                guard let p = buf.baseAddress else { return }
                memmove(p, p + consumed, rem * MemoryLayout<Float>.size)
            }
        }
        decimCount = rem

        pcm16OutBuf.withUnsafeBufferPointer { buf in
            if let base = buf.baseAddress {
                onPCM16Chunk?(UnsafeBufferPointer(start: base, count: outCount))
            }
        }
    }

    private func convertAndEmit(count: Int) {
        guard let converter, let inBuf = convInBuf, let outBuf = convOutBuf,
              let inPtr = inBuf.int16ChannelData?[0] else { return }
        let frames = min(count, Int(inBuf.frameCapacity))
        rawDrainBuf.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                memcpy(inPtr, base, frames * MemoryLayout<Int16>.size)
            }
        }
        inBuf.frameLength = AVAudioFrameCount(frames)
        outBuf.frameLength = outBuf.frameCapacity

        var provided = false
        var err: NSError?
        let status = converter.convert(to: outBuf, error: &err) { _, outStatus in
            if provided {
                outStatus.pointee = .noDataNow
                return nil
            }
            provided = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if (status == .haveData || status == .inputRanDry), outBuf.frameLength > 0,
           let outPtr = outBuf.int16ChannelData?[0] {
            onPCM16Chunk?(UnsafeBufferPointer(start: outPtr, count: Int(outBuf.frameLength)))
        }
    }

    private func installHardwareListenersLocked() {
        guard devicesListener == nil else { return }
        let devBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            DispatchQueue.main.async { self?.onRouteChanged?() }
        }
        let defBlock: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            DispatchQueue.main.async { self?.onRouteChanged?() }
        }
        devicesListener = devBlock
        defaultListener = defBlock

        var dAddr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var fAddr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &dAddr, controlQueue, devBlock)
        AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &fAddr, controlQueue, defBlock)
    }

    private func removeHardwareListenersLocked() {
        removeSampleRateListenerLocked()
        if let devBlock = devicesListener {
            var dAddr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &dAddr, controlQueue, devBlock)
            devicesListener = nil
        }
        if let defBlock = defaultListener {
            var fAddr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &fAddr, controlQueue, defBlock)
            defaultListener = nil
        }
    }

    private func installSampleRateListenerLocked(for deviceID: AudioDeviceID) {
        removeSampleRateListenerLocked()
        let block: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            DispatchQueue.main.async { self?.onRouteChanged?() }
        }
        sampleRateListener = block
        observedRateDevice = deviceID
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        AudioObjectAddPropertyListenerBlock(deviceID, &addr, controlQueue, block)
    }

    private func removeSampleRateListenerLocked() {
        guard observedRateDevice != 0, let block = sampleRateListener else { return }
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        AudioObjectRemovePropertyListenerBlock(observedRateDevice, &addr, controlQueue, block)
        sampleRateListener = nil
        observedRateDevice = 0
    }

    // MARK: - Device enumeration

    public static func defaultInputDeviceID() -> AudioDeviceID {
        var devID: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &devID) == noErr else {
            return 0
        }
        return devID
    }

    public static func listInputDevices() -> [AudioInputDevice] {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
              size > 0 else { return [] }
        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var ids = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr else {
            return []
        }

        let defID = defaultInputDeviceID()
        var out: [AudioInputDevice] = []
        for id in ids {
            guard inputChannelCount(for: id) > 0 else { continue }
            let name = stringProperty(id, selector: kAudioObjectPropertyName) ?? "Input \(id)"
            let uid = stringProperty(id, selector: kAudioDevicePropertyDeviceUID) ?? "\(id)"
            var transport: UInt32 = 0
            var tSize = UInt32(MemoryLayout<UInt32>.size)
            var tAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyTransportType, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            AudioObjectGetPropertyData(id, &tAddr, 0, nil, &tSize, &transport)

            var rate: Float64 = 48000
            var rSize = UInt32(MemoryLayout<Float64>.size)
            var rAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
            AudioObjectGetPropertyData(id, &rAddr, 0, nil, &rSize, &rate)

            out.append(AudioInputDevice(id: id, uid: uid, name: name, transportType: transport, sampleRate: rate, isDefault: id == defID))
        }
        return out.sorted { lhs, rhs in
            if lhs.isBuiltIn != rhs.isBuiltIn { return lhs.isBuiltIn }
            if lhs.isDefault != rhs.isDefault { return lhs.isDefault }
            return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
        }
    }

    public static func resolveDevice(policy: InputDevicePolicy, specificUID: String?) -> AudioInputDevice? {
        let all = listInputDevices()
        guard !all.isEmpty else { return nil }
        switch policy {
        case .specific:
            if let specificUID, let match = all.first(where: { $0.uid == specificUID }) {
                return match
            }
            return all.first(where: { $0.isBuiltIn }) ?? all.first(where: { $0.isDefault }) ?? all.first
        case .builtInPreferred:
            if let builtIn = all.first(where: { $0.isBuiltIn }) {
                return builtIn
            }
            return all.first(where: { !$0.isBluetooth && !$0.isVirtual }) ?? all.first(where: { $0.isDefault }) ?? all.first
        case .systemDefault:
            return all.first(where: { $0.isDefault }) ?? all.first
        }
    }

    private static func inputChannelCount(for deviceID: AudioDeviceID) -> Int {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration, mScope: kAudioObjectPropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &addr, 0, nil, &size) == noErr, size > 0 else { return 0 }
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { raw.deallocate() }
        let abl = raw.assumingMemoryBound(to: AudioBufferList.self)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, abl) == noErr else { return 0 }
        let list = UnsafeMutableAudioBufferListPointer(abl)
        return list.reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    private static func stringProperty(_ deviceID: AudioDeviceID, selector: AudioObjectPropertySelector) -> String? {
        var cfStr: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &cfStr) == noErr else { return nil }
        return cfStr?.takeRetainedValue() as String?
    }

    public static func scaledBufferFrames(preferredAt48k: UInt32, sampleRate: Double) -> UInt32 {
        guard preferredAt48k > 0, sampleRate > 0 else { return max(256, preferredAt48k) }
        let target = Double(preferredAt48k) * (sampleRate / 48000.0)
        let exp = max(8.0, min(14.0, log2(max(256.0, target)).rounded()))
        return UInt32(1 << Int(exp))
    }

    private static func clampBufferFrames(_ desired: UInt32, for deviceID: AudioDeviceID) -> UInt32 {
        var range = AudioValueRange()
        var size = UInt32(MemoryLayout<AudioValueRange>.size)
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyBufferFrameSizeRange, mScope: kAudioObjectPropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
        guard AudioObjectGetPropertyData(deviceID, &addr, 0, nil, &size, &range) == noErr,
              range.mMaximum >= range.mMinimum, range.mMaximum > 0 else {
            return desired
        }
        return UInt32(max(range.mMinimum, min(range.mMaximum, Double(desired))))
    }
}
