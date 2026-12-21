// Direct zero-dependency ARM64 NEON (vdotq_s32) streaming INT8 inference engine
// for microWakeWord v2 MixedNet `.tflite` models.
//
// Reads weights, per-channel quantization parameters, and CALL_ONCE initial state
// values directly from the TFLite FlatBuffer. Uses mirrored (2*K) ring buffers so
// every temporal slice is contiguous with zero CONCATENATION/STRIDED_SLICE copies,
// zero per-invoke heap allocations, and instant memset resets.

#include "mixednet_neon.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace {

// ---- Minimal bounds-checked TFLite FlatBuffer reader ----

struct FBReader {
    const uint8_t *data = nullptr;
    size_t size = 0;

    bool ok(size_t off, size_t n) const {
        return off <= size && n <= size - off;
    }
    uint8_t u8(size_t off) const { return ok(off, 1) ? data[off] : 0; }
    uint16_t u16(size_t off) const {
        uint16_t v = 0;
        if (ok(off, 2)) std::memcpy(&v, data + off, 2);
        return v;
    }
    uint32_t u32(size_t off) const {
        uint32_t v = 0;
        if (ok(off, 4)) std::memcpy(&v, data + off, 4);
        return v;
    }
    int32_t i32(size_t off) const {
        int32_t v = 0;
        if (ok(off, 4)) std::memcpy(&v, data + off, 4);
        return v;
    }
    int64_t i64(size_t off) const {
        int64_t v = 0;
        if (ok(off, 8)) std::memcpy(&v, data + off, 8);
        return v;
    }
    float f32(size_t off) const {
        float v = 0.0f;
        if (ok(off, 4)) std::memcpy(&v, data + off, 4);
        return v;
    }

    size_t field(size_t tab, size_t idx) const {
        if (!ok(tab, 4)) return 0;
        const int64_t vt_s = static_cast<int64_t>(tab) - static_cast<int64_t>(i32(tab));
        if (vt_s < 0) return 0;
        const size_t vt = static_cast<size_t>(vt_s);
        if (!ok(vt, 4)) return 0;
        const uint16_t vlen = u16(vt);
        const size_t voff = 4 + idx * 2;
        if (voff + 2 > vlen || !ok(vt, vlen)) return 0;
        const uint16_t fo = u16(vt + voff);
        return (fo && ok(tab, fo)) ? (tab + fo) : 0;
    }

    size_t follow(size_t f) const {
        if (!f || !ok(f, 4)) return 0;
        const uint32_t rel = u32(f);
        return (rel > 0 && ok(f, rel)) ? (f + rel) : 0;
    }

    bool vec(size_t f, size_t &ptr, size_t &len) const {
        ptr = 0;
        len = 0;
        const size_t v = follow(f);
        if (!v || !ok(v, 4)) return false;
        len = u32(v);
        ptr = v + 4;
        return ptr <= size;
    }
};

struct FBTensor {
    std::vector<int32_t> shape;
    uint8_t type = 0; // 2=INT32, 3=UINT8, 9=INT8
    size_t buf_off = 0;
    size_t buf_len = 0;
    std::vector<float> scales;
    std::vector<int64_t> zero_points;
};

struct FBOp {
    int32_t code = 0; // 3=CONV_2D, 4=DEPTHWISE_CONV_2D, 9=FULLY_CONNECTED, 14=LOGISTIC, 114=QUANTIZE
    std::vector<int32_t> inputs;
    std::vector<int32_t> outputs;
    int32_t stride_h = 1;
    uint8_t fused_act = 0; // 0=NONE, 1=RELU
};

constexpr int32_t kOpConv2D = 3;
constexpr int32_t kOpDepthwiseConv2D = 4;
constexpr int32_t kOpFullyConnected = 9;
constexpr uint8_t kTypeInt32 = 2;
constexpr uint8_t kTypeUInt8 = 3;
constexpr uint8_t kTypeInt8 = 9;

// ---- Exact TFLite / gemmlowp INT8 requantization ----

struct QuantChannel {
    int32_t eff_bias;
    int32_t multiplier;
    int8_t left_shift;
    int8_t right_shift;
};

void compute_quant_multiplier(double real_mult, int32_t &out_mult, int8_t &out_left, int8_t &out_right) {
    if (real_mult <= 0.0 || !std::isfinite(real_mult)) {
        out_mult = 0;
        out_left = 0;
        out_right = 0;
        return;
    }
    int shift = 0;
    const double q = std::frexp(real_mult, &shift);
    int64_t q_fixed = static_cast<int64_t>(std::llround(q * static_cast<double>(1LL << 31)));
    if (q_fixed == (1LL << 31)) {
        q_fixed /= 2;
        shift += 1;
    }
    if (shift < -31) {
        shift = 0;
        q_fixed = 0;
    }
    if (shift > 30) {
        shift = 30;
        q_fixed = (1LL << 31) - 1;
    }
    out_mult = static_cast<int32_t>(q_fixed);
    out_left = static_cast<int8_t>(shift > 0 ? shift : 0);
    out_right = static_cast<int8_t>(shift > 0 ? 0 : -shift);
}

inline int8_t requantize(int32_t acc, const QuantChannel &qc, int32_t out_zp, int32_t act_min, int32_t act_max) {
    const int64_t shifted = static_cast<int64_t>(acc) * (1LL << qc.left_shift);
    const int64_t ab = shifted * static_cast<int64_t>(qc.multiplier);
    const int64_t nudge = ab >= 0 ? (1LL << 30) : (1LL - (1LL << 30));
    int32_t high = static_cast<int32_t>((ab + nudge) / (1LL << 31));
    if (qc.right_shift > 0) {
        const int32_t mask = (1 << qc.right_shift) - 1;
        const int32_t rem = high & mask;
        const int32_t threshold = (mask >> 1) + (high < 0 ? 1 : 0);
        high = (high >> qc.right_shift) + (rem > threshold ? 1 : 0);
    }
    int32_t y = high + out_zp;
    if (y < act_min) y = act_min;
    if (y > act_max) y = act_max;
    return static_cast<int8_t>(y);
}

// ---- Mirrored (2*K) temporal ring buffer ----

struct RingState {
    int K = 0;
    int C = 0;
    int head = 0;
    uint8_t init_byte = 0x80; // int8(-128)
    alignas(16) std::vector<int8_t> buf;

    void init(int k, int c, uint8_t init_val) {
        K = k;
        C = c;
        init_byte = init_val;
        buf.resize(static_cast<size_t>(2 * K * C));
        reset();
    }

    void reset() {
        std::memset(buf.data(), init_byte, buf.size());
        head = 0;
    }

    inline void push_row(const int8_t *row) {
        std::memcpy(buf.data() + static_cast<size_t>(head * C), row, static_cast<size_t>(C));
        std::memcpy(buf.data() + static_cast<size_t>((head + K) * C), row, static_cast<size_t>(C));
        head += 1;
        if (head == K) head = 0;
    }

    inline const int8_t *contiguous() const {
        return buf.data() + static_cast<size_t>(head * C);
    }
};

// ---- NEON quantized kernels ----

// Exact INT8 dot product (len must be a multiple of 8; uses vdotq_s32 on 16-byte chunks).
inline int32_t dot_s8(const int8_t *a, const int8_t *b, int len) {
    int i = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (; i + 32 <= len; i += 32) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
        acc1 = vdotq_s32(acc1, vld1q_s8(a + i + 16), vld1q_s8(b + i + 16));
    }
    for (; i + 16 <= len; i += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    if (i + 8 <= len) {
        int16x8_t p = vmull_s8(vld1_s8(a + i), vld1_s8(b + i));
        sum += vaddlvq_s16(p);
        i += 8;
    }
#elif defined(__ARM_NEON)
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 8 <= len; i += 8) {
        int16x8_t p = vmull_s8(vld1_s8(a + i), vld1_s8(b + i));
        acc = vpadalq_s16(acc, p);
    }
    int32_t sum = vaddvq_s32(acc);
#else
    int32_t sum = 0;
#endif
    for (; i < len; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
}

struct DenseLayer {
    int out_c = 0;
    int in_len = 0;
    int32_t out_zp = 0;
    int32_t act_min = -128;
    int32_t act_max = 127;
    std::vector<int8_t> weights; // [out_c, in_len]
    std::vector<QuantChannel> q;

    void run(const int8_t *in, int8_t *out) const {
        const int8_t *w = weights.data();
        const int len = in_len;
        const int oc = out_c;
        for (int c = 0; c < oc; ++c) {
            const int32_t acc = dot_s8(in, w + static_cast<size_t>(c * len), len) + q[c].eff_bias;
            out[c] = requantize(acc, q[c], out_zp, act_min, act_max);
        }
    }
};

struct DepthwiseLayer {
    int K = 0;
    int C = 0; // multiple of 8 (32 or 64)
    int32_t out_zp = 0;
    int32_t act_min = -128;
    int32_t act_max = 127;
    std::vector<int8_t> weights; // [K, C], zero-padded at leading timesteps for split MixConv
    std::vector<QuantChannel> q;

    void run(const int8_t *in, int8_t *out) const {
        const int k_max = K;
        const int ch = C;
        const int8_t *w = weights.data();
#if defined(__ARM_NEON)
        for (int c = 0; c < ch; c += 8) {
            int32x4_t acc_lo = vdupq_n_s32(0);
            int32x4_t acc_hi = vdupq_n_s32(0);
            const int8_t *ip = in + c;
            const int8_t *wp = w + c;
            for (int t = 0; t < k_max; ++t) {
                const int16x8_t p = vmull_s8(vld1_s8(ip), vld1_s8(wp));
                acc_lo = vaddw_s16(acc_lo, vget_low_s16(p));
                acc_hi = vaddw_s16(acc_hi, vget_high_s16(p));
                ip += ch;
                wp += ch;
            }
            int32_t tmp[8];
            vst1q_s32(tmp, acc_lo);
            vst1q_s32(tmp + 4, acc_hi);
            for (int j = 0; j < 8; ++j) {
                out[c + j] = requantize(tmp[j] + q[c + j].eff_bias, q[c + j], out_zp, act_min, act_max);
            }
        }
#else
        for (int c = 0; c < ch; ++c) {
            int32_t acc = q[c].eff_bias;
            for (int t = 0; t < k_max; ++t) {
                acc += static_cast<int32_t>(in[t * ch + c]) * static_cast<int32_t>(w[t * ch + c]);
            }
            out[c] = requantize(acc, q[c], out_zp, act_min, act_max);
        }
#endif
    }
};

// ---- Helpers to populate layers from FlatBuffer tensors ----

bool all_zero(const std::vector<int64_t> &zps) {
    for (int64_t z : zps) {
        if (z != 0) return false;
    }
    return true;
}

bool build_dense(
    const FBReader &fb,
    const FBTensor &in_t,
    const FBTensor &w_t,
    const FBTensor &b_t,
    const FBTensor &out_t,
    uint8_t fused_act,
    int out_c,
    int in_len,
    DenseLayer &dst
) {
    if (w_t.type != kTypeInt8 || b_t.type != kTypeInt32 || in_t.type != kTypeInt8 || out_t.type != kTypeInt8) return false;
    if (in_t.scales.size() != 1 || out_t.scales.size() != 1) return false;
    if (in_t.zero_points.size() != 1 || out_t.zero_points.size() != 1) return false;
    if (w_t.scales.size() != 1 && static_cast<int>(w_t.scales.size()) != out_c) return false;
    if (!all_zero(w_t.zero_points)) return false;
    if (w_t.buf_len != static_cast<size_t>(out_c * in_len)) return false;
    if (b_t.buf_len != static_cast<size_t>(out_c) * 4) return false;
    if (fused_act != 0 && fused_act != 1) return false;

    dst.out_c = out_c;
    dst.in_len = in_len;
    dst.out_zp = static_cast<int32_t>(out_t.zero_points[0]);
    dst.act_min = (fused_act == 1) ? std::max<int32_t>(-128, dst.out_zp) : -128;
    dst.act_max = 127;
    dst.weights.resize(w_t.buf_len);
    std::memcpy(dst.weights.data(), fb.data + w_t.buf_off, w_t.buf_len);
    dst.q.resize(static_cast<size_t>(out_c));

    const int32_t in_zp = static_cast<int32_t>(in_t.zero_points[0]);
    const double in_scale = static_cast<double>(in_t.scales[0]);
    const double out_scale = static_cast<double>(out_t.scales[0]);

    for (int c = 0; c < out_c; ++c) {
        int32_t bias = fb.i32(b_t.buf_off + static_cast<size_t>(c) * 4);
        int32_t w_sum = 0;
        const int8_t *row = dst.weights.data() + static_cast<size_t>(c * in_len);
        for (int i = 0; i < in_len; ++i) w_sum += static_cast<int32_t>(row[i]);
        dst.q[c].eff_bias = bias - in_zp * w_sum;
        const double w_scale = static_cast<double>(w_t.scales.size() == 1 ? w_t.scales[0] : w_t.scales[c]);
        compute_quant_multiplier((in_scale * w_scale) / out_scale, dst.q[c].multiplier, dst.q[c].left_shift, dst.q[c].right_shift);
    }
    return true;
}

bool build_dw_single(
    const FBReader &fb,
    const FBTensor &in_t,
    const FBTensor &w_t,
    const FBTensor &b_t,
    const FBTensor &out_t,
    uint8_t fused_act,
    int K,
    int C,
    DepthwiseLayer &dst
) {
    if (w_t.type != kTypeInt8 || b_t.type != kTypeInt32 || in_t.type != kTypeInt8 || out_t.type != kTypeInt8) return false;
    if (C <= 0 || (C % 8) != 0) return false;
    if (in_t.scales.size() != 1 || out_t.scales.size() != 1) return false;
    if (in_t.zero_points.size() != 1 || out_t.zero_points.size() != 1) return false;
    if (static_cast<int>(w_t.scales.size()) != C || !all_zero(w_t.zero_points)) return false;
    if (w_t.buf_len != static_cast<size_t>(K * C) || b_t.buf_len != static_cast<size_t>(C) * 4) return false;
    if (fused_act != 0) return false;

    dst.K = K;
    dst.C = C;
    dst.out_zp = static_cast<int32_t>(out_t.zero_points[0]);
    dst.act_min = -128;
    dst.act_max = 127;
    dst.weights.resize(w_t.buf_len);
    std::memcpy(dst.weights.data(), fb.data + w_t.buf_off, w_t.buf_len);
    dst.q.resize(static_cast<size_t>(C));

    const int32_t in_zp = static_cast<int32_t>(in_t.zero_points[0]);
    const double in_scale = static_cast<double>(in_t.scales[0]);
    const double out_scale = static_cast<double>(out_t.scales[0]);

    for (int c = 0; c < C; ++c) {
        const int32_t bias = fb.i32(b_t.buf_off + static_cast<size_t>(c) * 4);
        int32_t w_sum = 0;
        for (int t = 0; t < K; ++t) w_sum += static_cast<int32_t>(dst.weights[t * C + c]);
        dst.q[c].eff_bias = bias - in_zp * w_sum;
        compute_quant_multiplier((in_scale * static_cast<double>(w_t.scales[c])) / out_scale,
                                 dst.q[c].multiplier, dst.q[c].left_shift, dst.q[c].right_shift);
    }
    return true;
}

bool build_dw_split(
    const FBReader &fb,
    const FBTensor &in_a, const FBTensor &w_a, const FBTensor &b_a, const FBTensor &out_a, uint8_t act_a, int Ka, int Ca,
    const FBTensor &in_b, const FBTensor &w_b, const FBTensor &b_b, const FBTensor &out_b, uint8_t act_b, int Kb, int Cb,
    DepthwiseLayer &dst
) {
    if (act_a != 0 || act_b != 0 || Ca != Cb || (Ca % 8) != 0) return false;
    if (out_a.scales.size() != 1 || out_b.scales.size() != 1) return false;
    if (out_a.zero_points.size() != 1 || out_b.zero_points.size() != 1) return false;
    if (std::fabs(out_a.scales[0] - out_b.scales[0]) > 1e-12f || out_a.zero_points[0] != out_b.zero_points[0]) return false;
    if (in_a.scales.size() != 1 || in_b.scales.size() != 1) return false;
    if (in_a.zero_points.size() != 1 || in_b.zero_points.size() != 1) return false;
    if (static_cast<int>(w_a.scales.size()) != Ca || static_cast<int>(w_b.scales.size()) != Cb) return false;
    if (!all_zero(w_a.zero_points) || !all_zero(w_b.zero_points)) return false;
    if (w_a.buf_len != static_cast<size_t>(Ka * Ca) || w_b.buf_len != static_cast<size_t>(Kb * Cb)) return false;
    if (b_a.buf_len != static_cast<size_t>(Ca) * 4 || b_b.buf_len != static_cast<size_t>(Cb) * 4) return false;

    const int K = std::max(Ka, Kb);
    const int C = Ca + Cb;
    dst.K = K;
    dst.C = C;
    dst.out_zp = static_cast<int32_t>(out_a.zero_points[0]);
    dst.act_min = -128;
    dst.act_max = 127;
    dst.weights.assign(static_cast<size_t>(K * C), 0);
    dst.q.resize(static_cast<size_t>(C));

    const auto *wa = reinterpret_cast<const int8_t *>(fb.data + w_a.buf_off);
    const auto *wb = reinterpret_cast<const int8_t *>(fb.data + w_b.buf_off);
    const int off_a = K - Ka; // align to most recent Ka frames
    const int off_b = K - Kb; // align to most recent Kb frames

    const int32_t zp_a = static_cast<int32_t>(in_a.zero_points[0]);
    const int32_t zp_b = static_cast<int32_t>(in_b.zero_points[0]);
    const double sc_in_a = static_cast<double>(in_a.scales[0]);
    const double sc_in_b = static_cast<double>(in_b.scales[0]);
    const double sc_out = static_cast<double>(out_a.scales[0]);

    for (int c = 0; c < Ca; ++c) {
        int32_t w_sum = 0;
        for (int t = 0; t < Ka; ++t) {
            const int8_t v = wa[t * Ca + c];
            dst.weights[(off_a + t) * C + c] = v;
            w_sum += static_cast<int32_t>(v);
        }
        const int32_t bias = fb.i32(b_a.buf_off + static_cast<size_t>(c) * 4);
        dst.q[c].eff_bias = bias - zp_a * w_sum;
        compute_quant_multiplier((sc_in_a * static_cast<double>(w_a.scales[c])) / sc_out,
                                 dst.q[c].multiplier, dst.q[c].left_shift, dst.q[c].right_shift);
    }
    for (int c = 0; c < Cb; ++c) {
        int32_t w_sum = 0;
        for (int t = 0; t < Kb; ++t) {
            const int8_t v = wb[t * Cb + c];
            dst.weights[(off_b + t) * C + (Ca + c)] = v;
            w_sum += static_cast<int32_t>(v);
        }
        const int32_t bias = fb.i32(b_b.buf_off + static_cast<size_t>(c) * 4);
        dst.q[Ca + c].eff_bias = bias - zp_b * w_sum;
        compute_quant_multiplier((sc_in_b * static_cast<double>(w_b.scales[c])) / sc_out,
                                 dst.q[Ca + c].multiplier, dst.q[Ca + c].left_shift, dst.q[Ca + c].right_shift);
    }
    return true;
}

bool shape_eq(const std::vector<int32_t> &s, std::initializer_list<int32_t> want) {
    if (s.size() != want.size()) return false;
    return std::equal(s.begin(), s.end(), want.begin());
}

} // namespace

struct WDMixedNet {
    WDMixedNetInfo info{};
    RingState st0, st1, st2, st3, st4, st5;
    DenseLayer conv0, pw1, pw2, pw3, pw4, fc;
    DepthwiseLayer dw1, dw2, dw3, dw4;
    float logistic_lut[256]{};
};

WDMixedNet *wd_mixednet_load(const char *model_path, WDMixedNetInfo *out_info) {
    if (!model_path) return nullptr;
    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs) return nullptr;
    const std::streamsize fsize = ifs.tellg();
    if (fsize < 64 || fsize > 4 * 1024 * 1024) return nullptr;
    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char *>(bytes.data()), fsize)) return nullptr;

    FBReader fb{bytes.data(), bytes.size()};
    if (std::memcmp(bytes.data() + 4, "TFL3", 4) != 0) return nullptr;
    const size_t root = fb.u32(0);
    if (!fb.ok(root, 4)) return nullptr;

    // Operator codes
    size_t op_p = 0, op_n = 0;
    if (!fb.vec(fb.field(root, 1), op_p, op_n)) return nullptr;
    std::vector<int32_t> opcodes(op_n);
    for (size_t i = 0; i < op_n; ++i) {
        const size_t t = fb.follow(op_p + i * 4);
        if (!t) return nullptr;
        const size_t dep_f = fb.field(t, 0);
        const size_t ext_f = fb.field(t, 3);
        opcodes[i] = ext_f ? fb.i32(ext_f) : (dep_f ? static_cast<int32_t>(fb.u8(dep_f)) : 0);
    }

    // Buffers
    size_t buf_p = 0, buf_n = 0;
    if (!fb.vec(fb.field(root, 4), buf_p, buf_n)) return nullptr;
    std::vector<std::pair<size_t, size_t>> bufs(buf_n);
    for (size_t i = 0; i < buf_n; ++i) {
        const size_t t = fb.follow(buf_p + i * 4);
        if (!t) continue;
        size_t dp = 0, dn = 0;
        if (fb.vec(fb.field(t, 0), dp, dn) && fb.ok(dp, dn)) {
            bufs[i] = {dp, dn};
        }
    }

    // Subgraphs
    size_t sg_p = 0, sg_n = 0;
    if (!fb.vec(fb.field(root, 2), sg_p, sg_n) || sg_n < 1) return nullptr;

    // Check Subgraph 1 (CALL_ONCE initializers): confirm every constant buffer is uniform 0x80 (int8 -128).
    uint8_t state_init_byte = 0x80;
    if (sg_n >= 2) {
        const size_t sg1 = fb.follow(sg_p + 4);
        size_t tp1 = 0, tn1 = 0;
        if (!sg1 || !fb.vec(fb.field(sg1, 0), tp1, tn1)) return nullptr;
        for (size_t i = 0; i < tn1; ++i) {
            const size_t t = fb.follow(tp1 + i * 4);
            if (!t) continue;
            const size_t bf = fb.field(t, 2);
            const uint32_t bi = bf ? fb.u32(bf) : 0;
            if (bi >= buf_n || bufs[bi].second == 0) continue;
            const uint8_t *p = bytes.data() + bufs[bi].first;
            for (size_t k = 0; k < bufs[bi].second; ++k) {
                if (p[k] != state_init_byte) return nullptr;
            }
        }
    }

    // Parse Subgraph 0 tensors & compute ops
    const size_t sg0 = fb.follow(sg_p);
    size_t tp = 0, tn = 0, opp = 0, opn = 0, inp_p = 0, inp_n = 0, outp_p = 0, outp_n = 0;
    if (!sg0 ||
        !fb.vec(fb.field(sg0, 0), tp, tn) ||
        !fb.vec(fb.field(sg0, 1), inp_p, inp_n) ||
        !fb.vec(fb.field(sg0, 2), outp_p, outp_n) ||
        !fb.vec(fb.field(sg0, 3), opp, opn)) {
        return nullptr;
    }
    if (inp_n != 1 || outp_n != 1) return nullptr;

    std::vector<FBTensor> tensors(tn);
    for (size_t i = 0; i < tn; ++i) {
        const size_t t = fb.follow(tp + i * 4);
        if (!t) return nullptr;
        size_t sp = 0, sn = 0;
        if (fb.vec(fb.field(t, 0), sp, sn)) {
            tensors[i].shape.resize(sn);
            for (size_t j = 0; j < sn; ++j) tensors[i].shape[j] = fb.i32(sp + j * 4);
        }
        const size_t tf = fb.field(t, 1);
        tensors[i].type = tf ? fb.u8(tf) : 0;
        const size_t bf = fb.field(t, 2);
        const uint32_t bi = bf ? fb.u32(bf) : 0;
        if (bi < buf_n) {
            tensors[i].buf_off = bufs[bi].first;
            tensors[i].buf_len = bufs[bi].second;
        }
        const size_t qt = fb.follow(fb.field(t, 4));
        if (qt) {
            size_t scp = 0, scn = 0, zpp = 0, zpn = 0;
            if (fb.vec(fb.field(qt, 2), scp, scn)) {
                tensors[i].scales.resize(scn);
                for (size_t j = 0; j < scn; ++j) tensors[i].scales[j] = fb.f32(scp + j * 4);
            }
            if (fb.vec(fb.field(qt, 3), zpp, zpn)) {
                tensors[i].zero_points.resize(zpn);
                for (size_t j = 0; j < zpn; ++j) tensors[i].zero_points[j] = fb.i64(zpp + j * 8);
            }
        }
    }

    const int32_t model_in_idx = fb.i32(inp_p);
    const int32_t model_out_idx = fb.i32(outp_p);
    if (model_in_idx < 0 || static_cast<size_t>(model_in_idx) >= tn) return nullptr;
    if (model_out_idx < 0 || static_cast<size_t>(model_out_idx) >= tn) return nullptr;
    const FBTensor &model_in = tensors[model_in_idx];
    const FBTensor &model_out = tensors[model_out_idx];
    if (!shape_eq(model_in.shape, {1, 3, 40}) || model_in.type != kTypeInt8) return nullptr;
    if (model_in.scales.size() != 1 || model_in.zero_points.size() != 1) return nullptr;
    if (model_in.zero_points[0] != -128) return nullptr;
    if (!shape_eq(model_out.shape, {1, 1}) || (model_out.type != kTypeUInt8 && model_out.type != kTypeInt8)) return nullptr;

    std::vector<FBOp> compute;
    for (size_t i = 0; i < opn; ++i) {
        const size_t o = fb.follow(opp + i * 4);
        if (!o) return nullptr;
        const size_t oif = fb.field(o, 0);
        const uint32_t oi = oif ? fb.u32(oif) : 0;
        if (oi >= opcodes.size()) return nullptr;
        const int32_t code = opcodes[oi];
        if (code != kOpConv2D && code != kOpDepthwiseConv2D && code != kOpFullyConnected) continue;
        FBOp op;
        op.code = code;
        size_t ip = 0, in_ = 0, op2 = 0, on2 = 0;
        if (!fb.vec(fb.field(o, 1), ip, in_) || !fb.vec(fb.field(o, 2), op2, on2)) return nullptr;
        if (in_ < 3 || on2 != 1) return nullptr;
        op.inputs = {fb.i32(ip), fb.i32(ip + 4), fb.i32(ip + 8)};
        op.outputs = {fb.i32(op2)};
        for (int32_t idx : op.inputs) if (idx < 0 || static_cast<size_t>(idx) >= tn) return nullptr;
        if (op.outputs[0] < 0 || static_cast<size_t>(op.outputs[0]) >= tn) return nullptr;

        const size_t opt = fb.follow(fb.field(o, 4));
        if (opt) {
            if (code == kOpConv2D) {
                if (size_t f = fb.field(opt, 2)) op.stride_h = fb.i32(f);
                if (size_t f = fb.field(opt, 3)) op.fused_act = fb.u8(f);
            } else if (code == kOpDepthwiseConv2D) {
                if (size_t f = fb.field(opt, 2)) op.stride_h = fb.i32(f);
                if (size_t f = fb.field(opt, 4)) op.fused_act = fb.u8(f);
            } else if (code == kOpFullyConnected) {
                if (size_t f = fb.field(opt, 0)) op.fused_act = fb.u8(f);
            }
        }
        compute.push_back(std::move(op));
    }

    // Match exact 12-op microWakeWord v2 MixedNet topology:
    // conv0, dw1, pw1, dw2a, dw2b, pw2, dw3a, dw3b, pw3, dw4, pw4, fc
    if (compute.size() != 12) return nullptr;
    const int32_t expected_codes[12] = {
        kOpConv2D,
        kOpDepthwiseConv2D, kOpConv2D,
        kOpDepthwiseConv2D, kOpDepthwiseConv2D, kOpConv2D,
        kOpDepthwiseConv2D, kOpDepthwiseConv2D, kOpConv2D,
        kOpDepthwiseConv2D, kOpConv2D,
        kOpFullyConnected,
    };
    for (int i = 0; i < 12; ++i) {
        if (compute[i].code != expected_codes[i]) return nullptr;
    }

    auto T = [&](int op_idx, int slot) -> const FBTensor & {
        return slot < 0 ? tensors[compute[op_idx].outputs[0]] : tensors[compute[op_idx].inputs[slot]];
    };

    const auto &w0 = T(0, 1).shape;
    const auto &w_dw1 = T(1, 1).shape;
    const auto &w_dw2a = T(3, 1).shape;
    const auto &w_dw2b = T(4, 1).shape;
    const auto &w_dw3a = T(6, 1).shape;
    const auto &w_dw3b = T(7, 1).shape;
    const auto &w_dw4 = T(9, 1).shape;
    const auto &w_fc = T(11, 1).shape;
    if (w0.size() != 4 || w_dw1.size() != 4 || w_dw2a.size() != 4 || w_dw2b.size() != 4 ||
        w_dw3a.size() != 4 || w_dw3b.size() != 4 || w_dw4.size() != 4 || w_fc.size() != 2) {
        return nullptr;
    }
    const int K0 = w0[1], K1 = w_dw1[1], K2a = w_dw2a[1], K2b = w_dw2b[1];
    const int K3a = w_dw3a[1], K3b = w_dw3b[1], K4 = w_dw4[1];
    if (compute[0].stride_h != 3 || w0[0] != 32 || w0[2] != 1 || w0[3] != 40 || K0 < 3 || K0 > 15) return nullptr;
    if (!shape_eq(w_dw1, {1, K1, 1, 32}) || !shape_eq(T(2, 1).shape, {64, 1, 1, 32})) return nullptr;
    if (!shape_eq(w_dw2a, {1, K2a, 1, 32}) || !shape_eq(w_dw2b, {1, K2b, 1, 32}) || !shape_eq(T(5, 1).shape, {64, 1, 1, 64})) return nullptr;
    if (!shape_eq(w_dw3a, {1, K3a, 1, 32}) || !shape_eq(w_dw3b, {1, K3b, 1, 32}) || !shape_eq(T(8, 1).shape, {64, 1, 1, 64})) return nullptr;
    if (!shape_eq(w_dw4, {1, K4, 1, 64}) || !shape_eq(T(10, 1).shape, {64, 1, 1, 64})) return nullptr;
    if (w_fc[0] != 1 || w_fc[1] <= 0 || (w_fc[1] % 64) != 0) return nullptr;
    const int T_fc = w_fc[1] / 64;

    // Verify all streaming state inputs carry zero_point == -128 (matching CALL_ONCE 0x80 init).
    if (T(0, -1).zero_points[0] != -128 || T(2, -1).zero_points[0] != -128 ||
        T(5, -1).zero_points[0] != -128 || T(8, -1).zero_points[0] != -128 ||
        T(10, -1).zero_points[0] != -128) {
        return nullptr;
    }

    auto *net = new (std::nothrow) WDMixedNet();
    if (!net) return nullptr;

    bool ok = true;
    ok &= build_dense(fb, T(0, 0), T(0, 1), T(0, 2), T(0, -1), compute[0].fused_act, 32, K0 * 40, net->conv0);
    ok &= build_dw_single(fb, T(1, 0), T(1, 1), T(1, 2), T(1, -1), compute[1].fused_act, K1, 32, net->dw1);
    ok &= build_dense(fb, T(2, 0), T(2, 1), T(2, 2), T(2, -1), compute[2].fused_act, 64, 32, net->pw1);
    ok &= build_dw_split(fb,
                         T(3, 0), T(3, 1), T(3, 2), T(3, -1), compute[3].fused_act, K2a, 32,
                         T(4, 0), T(4, 1), T(4, 2), T(4, -1), compute[4].fused_act, K2b, 32,
                         net->dw2);
    ok &= build_dense(fb, T(5, 0), T(5, 1), T(5, 2), T(5, -1), compute[5].fused_act, 64, 64, net->pw2);
    ok &= build_dw_split(fb,
                         T(6, 0), T(6, 1), T(6, 2), T(6, -1), compute[6].fused_act, K3a, 32,
                         T(7, 0), T(7, 1), T(7, 2), T(7, -1), compute[7].fused_act, K3b, 32,
                         net->dw3);
    ok &= build_dense(fb, T(8, 0), T(8, 1), T(8, 2), T(8, -1), compute[8].fused_act, 64, 64, net->pw3);
    ok &= build_dw_single(fb, T(9, 0), T(9, 1), T(9, 2), T(9, -1), compute[9].fused_act, K4, 64, net->dw4);
    ok &= build_dense(fb, T(10, 0), T(10, 1), T(10, 2), T(10, -1), compute[10].fused_act, 64, 64, net->pw4);
    ok &= build_dense(fb, T(11, 0), T(11, 1), T(11, 2), T(11, -1), compute[11].fused_act, 1, w_fc[1], net->fc);
    if (!ok) {
        delete net;
        return nullptr;
    }

    // Build exact 256-entry quantized logistic LUT from FC output int8 -> uint8 / 256.0f
    const FBTensor &fc_out = T(11, -1);
    const double fc_scale = static_cast<double>(fc_out.scales[0]);
    const int32_t fc_zp = static_cast<int32_t>(fc_out.zero_points[0]);
    for (int qi = -128; qi <= 127; ++qi) {
        const double x = static_cast<double>(qi - fc_zp) * fc_scale;
        const double sig = 1.0 / (1.0 + std::exp(-x));
        long q8 = std::lround(sig * 256.0);
        if (q8 < 0) q8 = 0;
        if (q8 > 255) q8 = 255;
        net->logistic_lut[qi + 128] = static_cast<float>(q8) * (1.0f / 256.0f);
    }

    net->st0.init(K0, 40, state_init_byte);
    net->st1.init(K1, 32, state_init_byte);
    net->st2.init(std::max(K2a, K2b), 64, state_init_byte);
    net->st3.init(std::max(K3a, K3b), 64, state_init_byte);
    net->st4.init(K4, 64, state_init_byte);
    net->st5.init(T_fc, 64, state_init_byte);

    net->info.stride = 3;
    net->info.feature_size = 40;
    net->info.input_scale = model_in.scales[0];
    net->info.input_zero_point = static_cast<int32_t>(model_in.zero_points[0]);
    net->info.output_scale = model_out.scales.empty() ? (1.0f / 256.0f) : model_out.scales[0];
    net->info.output_zero_point = model_out.zero_points.empty() ? 0 : static_cast<int32_t>(model_out.zero_points[0]);
    if (out_info) *out_info = net->info;
    return net;
}

void wd_mixednet_destroy(WDMixedNet *net) {
    delete net;
}

void wd_mixednet_reset(WDMixedNet *net) {
    if (!net) return;
    net->st0.reset();
    net->st1.reset();
    net->st2.reset();
    net->st3.reset();
    net->st4.reset();
    net->st5.reset();
}

float wd_mixednet_invoke(WDMixedNet *net, const int8_t *input_int8) {
    alignas(16) int8_t b32[32];
    alignas(16) int8_t b64a[64];
    alignas(16) int8_t b64b[64];
    int8_t logit = -128;

    net->st0.push_row(input_int8);
    net->st0.push_row(input_int8 + 40);
    net->st0.push_row(input_int8 + 80);

    net->conv0.run(net->st0.contiguous(), b32);
    net->st1.push_row(b32);

    net->dw1.run(net->st1.contiguous(), b32);
    net->pw1.run(b32, b64a);
    net->st2.push_row(b64a);

    net->dw2.run(net->st2.contiguous(), b64b);
    net->pw2.run(b64b, b64a);
    net->st3.push_row(b64a);

    net->dw3.run(net->st3.contiguous(), b64b);
    net->pw3.run(b64b, b64a);
    net->st4.push_row(b64a);

    net->dw4.run(net->st4.contiguous(), b64b);
    net->pw4.run(b64b, b64a);
    net->st5.push_row(b64a);

    net->fc.run(net->st5.contiguous(), &logit);
    return net->logistic_lut[static_cast<int>(logit) + 128];
}
