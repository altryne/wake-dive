import Darwin

/// Single AUHAL producer and one consumer on the processing queue.
/// Stable storage and atomic cursor publication keep allocation and locks out
/// of the realtime callback. Only the owning side advances each cursor.
final class AudioRing {
    private let samples: UnsafeMutablePointer<Int16>
    private let capacity: Int
    private let cursors: UnsafeMutablePointer<Int64>

    init(_ capacity: Int) {
        precondition(capacity > 0)
        self.capacity = capacity
        samples = .allocate(capacity: capacity)
        samples.initialize(repeating: 0, count: capacity)
        cursors = .allocate(capacity: 2)
        cursors.initialize(repeating: 0, count: 2)
    }

    deinit {
        samples.deallocate()
        cursors.deallocate()
    }

    var available: UInt32 {
        let r = OSAtomicAdd64Barrier(0, cursors)
        let w = OSAtomicAdd64Barrier(0, cursors + 1)
        return UInt32(w - r)
    }

    func write(_ input: UnsafePointer<Int16>?, _ count: UInt32) -> UInt32 {
        guard let input else { return 0 }
        let w = Int(OSAtomicAdd64Barrier(0, cursors + 1))
        let r = Int(OSAtomicAdd64Barrier(0, cursors))
        let n = min(Int(count), capacity - (w - r))
        let offset = w % capacity
        let first = min(n, capacity - offset)
        (samples + offset).update(from: input, count: first)
        samples.update(from: input + first, count: n - first)
        OSAtomicAdd64Barrier(Int64(n), cursors + 1)
        return UInt32(n)
    }

    func read(_ output: UnsafeMutablePointer<Int16>?, _ count: UInt32) -> UInt32 {
        guard let output else { return 0 }
        let r = Int(OSAtomicAdd64Barrier(0, cursors))
        let w = Int(OSAtomicAdd64Barrier(0, cursors + 1))
        let n = min(Int(count), w - r)
        let offset = r % capacity
        let first = min(n, capacity - offset)
        output.update(from: samples + offset, count: first)
        (output + first).update(from: samples, count: n - first)
        OSAtomicAdd64Barrier(Int64(n), cursors)
        return UInt32(n)
    }
}
