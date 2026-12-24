import BloodWake

public enum KaldiFbank {
    public static let sampleRate = 16000
    public static let numBins = 80

    public static func extract(pcm16: UnsafeBufferPointer<Int16>, applyCMN: Bool = true) -> (data: [Float], frames: Int) {
        guard pcm16.count >= 160 else { return ([], 0) }
        let count = ((pcm16.count + 80) / 160) * numBins
        var data = [Float](repeating: 0, count: count)
        let frames = wd_fbank(pcm16.baseAddress, pcm16.count, applyCMN ? 1 : 0, &data, count)
        guard frames > 0 else { return ([], 0) }
        return (data, Int(frames))
    }

    public static func extract(pcm16: [Int16], applyCMN: Bool = true) -> (data: [Float], frames: Int) {
        pcm16.withUnsafeBufferPointer { extract(pcm16: $0, applyCMN: applyCMN) }
    }
}
