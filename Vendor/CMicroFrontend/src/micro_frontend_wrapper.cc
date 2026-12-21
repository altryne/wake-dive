#include "micro_frontend_wrapper.h"
#include "mixednet_neon.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

extern "C" {
#include "tensorflow/lite/experimental/microfrontend/lib/frontend.h"
#include "tensorflow/lite/experimental/microfrontend/lib/frontend_util.h"
}

namespace {

constexpr uint8_t kFeatureStepMs = 10;
constexpr uint8_t kFeatureSize = 40;
constexpr uint8_t kFeatureDurationMs = 30;
constexpr uint16_t kSampleRate = 16000;
constexpr size_t kSamplesPerChunk = kFeatureStepMs * (kSampleRate / 1000); // 160
constexpr float kFloat32Scale = 0.0390625f;
constexpr int32_t kTfLiteUInt8 = 3;
constexpr int32_t kTfLiteInt8 = 9;
constexpr int32_t kTfLiteOk = 0;

struct TfLiteQuantizationParams {
    float scale;
    int32_t zero_point;
};

using FnModelCreateFromFile = void *(*)(const char *);
using FnModelDelete = void (*)(void *);
using FnOptionsCreate = void *(*)();
using FnOptionsDelete = void (*)(void *);
using FnOptionsSetNumThreads = void (*)(void *, int32_t);
using FnInterpreterCreate = void *(*)(const void *, const void *);
using FnInterpreterDelete = void (*)(void *);
using FnInterpreterAllocateTensors = int32_t (*)(void *);
using FnInterpreterInvoke = int32_t (*)(void *);
using FnInterpreterGetInputTensor = void *(*)(const void *, int32_t);
using FnInterpreterGetOutputTensor = const void *(*)(const void *, int32_t);
using FnTensorType = int32_t (*)(const void *);
using FnTensorDim = int32_t (*)(const void *, int32_t);
using FnTensorByteSize = size_t (*)(const void *);
using FnTensorQuantizationParams = TfLiteQuantizationParams (*)(const void *);
using FnTensorCopyFromBuffer = int32_t (*)(void *, const void *, size_t);
using FnTensorCopyToBuffer = int32_t (*)(const void *, void *, size_t);

struct TfLiteAPI {
    void *handle = nullptr;
    FnModelCreateFromFile ModelCreateFromFile = nullptr;
    FnModelDelete ModelDelete = nullptr;
    FnOptionsCreate OptionsCreate = nullptr;
    FnOptionsDelete OptionsDelete = nullptr;
    FnOptionsSetNumThreads OptionsSetNumThreads = nullptr;
    FnInterpreterCreate InterpreterCreate = nullptr;
    FnInterpreterDelete InterpreterDelete = nullptr;
    FnInterpreterAllocateTensors InterpreterAllocateTensors = nullptr;
    FnInterpreterInvoke InterpreterInvoke = nullptr;
    FnInterpreterGetInputTensor InterpreterGetInputTensor = nullptr;
    FnInterpreterGetOutputTensor InterpreterGetOutputTensor = nullptr;
    FnTensorType TensorType = nullptr;
    FnTensorDim TensorDim = nullptr;
    FnTensorByteSize TensorByteSize = nullptr;
    FnTensorQuantizationParams TensorQuantizationParams = nullptr;
    FnTensorCopyFromBuffer TensorCopyFromBuffer = nullptr;
    FnTensorCopyToBuffer TensorCopyToBuffer = nullptr;
};

void set_err(char *buf, size_t len, const char *msg) {
    if (buf && len > 0) {
        std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
    }
}

bool load_api(TfLiteAPI &api, const char *dylib_path, char *err, size_t err_len) {
    api.handle = dlopen(dylib_path, RTLD_NOW | RTLD_LOCAL);
    if (!api.handle) {
        set_err(err, err_len, dlerror());
        return false;
    }
#define LOAD_SYM(field, name)                                                   \
    do {                                                                        \
        api.field = reinterpret_cast<decltype(api.field)>(dlsym(api.handle, name)); \
        if (!api.field) {                                                       \
            set_err(err, err_len, "missing symbol: " name);                     \
            return false;                                                       \
        }                                                                       \
    } while (0)

    LOAD_SYM(ModelCreateFromFile, "TfLiteModelCreateFromFile");
    LOAD_SYM(ModelDelete, "TfLiteModelDelete");
    LOAD_SYM(OptionsCreate, "TfLiteInterpreterOptionsCreate");
    LOAD_SYM(OptionsDelete, "TfLiteInterpreterOptionsDelete");
    LOAD_SYM(OptionsSetNumThreads, "TfLiteInterpreterOptionsSetNumThreads");
    LOAD_SYM(InterpreterCreate, "TfLiteInterpreterCreate");
    LOAD_SYM(InterpreterDelete, "TfLiteInterpreterDelete");
    LOAD_SYM(InterpreterAllocateTensors, "TfLiteInterpreterAllocateTensors");
    LOAD_SYM(InterpreterInvoke, "TfLiteInterpreterInvoke");
    LOAD_SYM(InterpreterGetInputTensor, "TfLiteInterpreterGetInputTensor");
    LOAD_SYM(InterpreterGetOutputTensor, "TfLiteInterpreterGetOutputTensor");
    LOAD_SYM(TensorType, "TfLiteTensorType");
    LOAD_SYM(TensorDim, "TfLiteTensorDim");
    LOAD_SYM(TensorByteSize, "TfLiteTensorByteSize");
    LOAD_SYM(TensorQuantizationParams, "TfLiteTensorQuantizationParams");
    LOAD_SYM(TensorCopyFromBuffer, "TfLiteTensorCopyFromBuffer");
    LOAD_SYM(TensorCopyToBuffer, "TfLiteTensorCopyToBuffer");
#undef LOAD_SYM
    return true;
}

void init_frontend_config(FrontendConfig *cfg) {
    cfg->window.size_ms = kFeatureDurationMs;
    cfg->window.step_size_ms = kFeatureStepMs;

    cfg->filterbank.num_channels = kFeatureSize;
    cfg->filterbank.lower_band_limit = 125.0f;
    cfg->filterbank.upper_band_limit = 7500.0f;

    cfg->noise_reduction.smoothing_bits = 10;
    cfg->noise_reduction.even_smoothing = 0.025f;
    cfg->noise_reduction.odd_smoothing = 0.06f;
    cfg->noise_reduction.min_signal_remaining = 0.05f;

    cfg->pcan_gain_control.enable_pcan = 1;
    cfg->pcan_gain_control.strength = 0.95f;
    cfg->pcan_gain_control.offset = 80.0f;
    cfg->pcan_gain_control.gain_bits = 21;

    cfg->log_scale.enable_log = 1;
    cfg->log_scale.scale_shift = 6;
}

} // namespace

struct WDMicroWakeWord {
    TfLiteAPI api;
    std::string model_path;
    int32_t num_threads = 1;

    WDMixedNet *native_net = nullptr;
    void *model = nullptr;
    void *options = nullptr;
    void *interpreter = nullptr;
    void *input_tensor = nullptr;
    const void *output_tensor = nullptr;

    WDMicroWakeWordInfo info{};

    FrontendConfig frontend_cfg{};
    FrontendState frontend_state{};
    bool frontend_initialized = false;

    // Pre-allocated scratch buffers (zero allocations in hot path)
    int16_t pcm_pending[kSamplesPerChunk * 4]{};
    size_t pcm_pending_count = 0;

    std::vector<uint8_t> quant_input; // stride * 40 bytes (reinterpreted as int8 when kTfLiteInt8)
    uint8_t quant_lut[1024]{};
    int32_t accumulated_frames = 0;
};

static bool rebuild_interpreter_only(WDMicroWakeWord *ctx, char *err, size_t err_len) {
    if (ctx->interpreter) {
        ctx->api.InterpreterDelete(ctx->interpreter);
        ctx->interpreter = nullptr;
    }
    ctx->interpreter = ctx->api.InterpreterCreate(ctx->model, ctx->options);
    if (!ctx->interpreter) {
        set_err(err, err_len, "TfLiteInterpreterCreate failed");
        return false;
    }
    if (ctx->api.InterpreterAllocateTensors(ctx->interpreter) != kTfLiteOk) {
        set_err(err, err_len, "TfLiteInterpreterAllocateTensors failed");
        return false;
    }
    ctx->input_tensor = ctx->api.InterpreterGetInputTensor(ctx->interpreter, 0);
    ctx->output_tensor = ctx->api.InterpreterGetOutputTensor(ctx->interpreter, 0);
    if (!ctx->input_tensor || !ctx->output_tensor) {
        set_err(err, err_len, "Failed to retrieve input/output tensors");
        return false;
    }
    ctx->accumulated_frames = 0;
    return true;
}

static void populate_quant_lut(WDMicroWakeWord *ctx) {
    ctx->quant_input.assign(static_cast<size_t>(ctx->info.stride) * kFeatureSize, 0);
    const float inv_scale = kFloat32Scale / ctx->info.input_scale;
    const float zp = static_cast<float>(ctx->info.input_zero_point);
    for (size_t v = 0; v < 1024; ++v) {
        const float q = std::nearbyintf(static_cast<float>(v) * inv_scale + zp);
        if (ctx->info.input_type == kTfLiteInt8) {
            const float clamped = q < -128.0f ? -128.0f : (q > 127.0f ? 127.0f : q);
            ctx->quant_lut[v] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
        } else {
            const float clamped = q < 0.0f ? 0.0f : (q > 255.0f ? 255.0f : q);
            ctx->quant_lut[v] = static_cast<uint8_t>(clamped);
        }
    }
    ctx->accumulated_frames = 0;
}

static bool build_interpreter(WDMicroWakeWord *ctx, char *err, size_t err_len) {
    if (ctx->interpreter) {
        ctx->api.InterpreterDelete(ctx->interpreter);
        ctx->interpreter = nullptr;
    }
    if (ctx->options) {
        ctx->api.OptionsDelete(ctx->options);
        ctx->options = nullptr;
    }
    if (ctx->model) {
        ctx->api.ModelDelete(ctx->model);
        ctx->model = nullptr;
    }

    ctx->model = ctx->api.ModelCreateFromFile(ctx->model_path.c_str());
    if (!ctx->model) {
        set_err(err, err_len, "TfLiteModelCreateFromFile failed");
        return false;
    }
    ctx->options = ctx->api.OptionsCreate();
    if (!ctx->options) {
        set_err(err, err_len, "TfLiteInterpreterOptionsCreate failed");
        return false;
    }
    ctx->api.OptionsSetNumThreads(ctx->options, ctx->num_threads > 0 ? ctx->num_threads : 1);

    if (!rebuild_interpreter_only(ctx, err, err_len)) {
        return false;
    }

    ctx->info.stride = ctx->api.TensorDim(ctx->input_tensor, 1);
    ctx->info.feature_size = ctx->api.TensorDim(ctx->input_tensor, 2);
    ctx->info.input_type = ctx->api.TensorType(ctx->input_tensor);
    ctx->info.output_type = ctx->api.TensorType(ctx->output_tensor);

    auto iq = ctx->api.TensorQuantizationParams(ctx->input_tensor);
    auto oq = ctx->api.TensorQuantizationParams(ctx->output_tensor);
    ctx->info.input_scale = iq.scale;
    ctx->info.input_zero_point = iq.zero_point;
    ctx->info.output_scale = oq.scale;
    ctx->info.output_zero_point = oq.zero_point;

    if (ctx->info.feature_size != kFeatureSize || ctx->info.stride <= 0) {
        set_err(err, err_len, "Unexpected input tensor shape (expected [1, stride, 40])");
        return false;
    }
    if ((ctx->info.input_type != kTfLiteUInt8 && ctx->info.input_type != kTfLiteInt8) ||
        (ctx->info.output_type != kTfLiteUInt8 && ctx->info.output_type != kTfLiteInt8)) {
        set_err(err, err_len, "Unsupported quantized tensor dtype (expected int8 or uint8)");
        return false;
    }

    populate_quant_lut(ctx);
    return true;
}

extern "C" {

WDMicroWakeWord *wd_mww_create(
    const char *dylib_path,
    const char *model_path,
    int32_t num_threads,
    char *err_buf,
    size_t err_buf_len
) {
    if (!model_path || !*model_path) {
        set_err(err_buf, err_buf_len, "model_path is required");
        return nullptr;
    }
    auto *ctx = new (std::nothrow) WDMicroWakeWord();
    if (!ctx) {
        set_err(err_buf, err_buf_len, "out of memory");
        return nullptr;
    }
    ctx->model_path = model_path;
    ctx->num_threads = num_threads;

    // Prefer the direct zero-dependency NEON MixedNet engine unless disabled for parity testing.
    const char *force_tflite = std::getenv("WAKEDIVE_FORCE_TFLITE");
    WDMixedNetInfo ninfo{};
    if ((!force_tflite || force_tflite[0] == '0') &&
        (ctx->native_net = wd_mixednet_load(model_path, &ninfo)) != nullptr) {
        ctx->info.stride = ninfo.stride;
        ctx->info.feature_size = ninfo.feature_size;
        ctx->info.input_type = kTfLiteInt8;
        ctx->info.output_type = kTfLiteUInt8;
        ctx->info.using_native_neon = 1;
        ctx->info.input_scale = ninfo.input_scale;
        ctx->info.input_zero_point = ninfo.input_zero_point;
        ctx->info.output_scale = ninfo.output_scale;
        ctx->info.output_zero_point = ninfo.output_zero_point;
        populate_quant_lut(ctx);
    } else {
        if (!dylib_path || !*dylib_path) {
            set_err(err_buf, err_buf_len, "Model is not a supported MixedNet topology and libtensorflowlite_c.dylib was not provided");
            wd_mww_destroy(ctx);
            return nullptr;
        }
        if (!load_api(ctx->api, dylib_path, err_buf, err_buf_len)) {
            wd_mww_destroy(ctx);
            return nullptr;
        }
        if (!build_interpreter(ctx, err_buf, err_buf_len)) {
            wd_mww_destroy(ctx);
            return nullptr;
        }
        ctx->info.using_native_neon = 0;
    }

    init_frontend_config(&ctx->frontend_cfg);
    if (!FrontendPopulateState(&ctx->frontend_cfg, &ctx->frontend_state, kSampleRate)) {
        set_err(err_buf, err_buf_len, "FrontendPopulateState failed");
        wd_mww_destroy(ctx);
        return nullptr;
    }
    ctx->frontend_initialized = true;
    return ctx;
}

void wd_mww_destroy(WDMicroWakeWord *ctx) {
    if (!ctx) return;
    if (ctx->frontend_initialized) {
        FrontendFreeStateContents(&ctx->frontend_state);
        ctx->frontend_initialized = false;
    }
    if (ctx->native_net) {
        wd_mixednet_destroy(ctx->native_net);
        ctx->native_net = nullptr;
    }
    if (ctx->interpreter && ctx->api.InterpreterDelete) {
        ctx->api.InterpreterDelete(ctx->interpreter);
    }
    if (ctx->options && ctx->api.OptionsDelete) {
        ctx->api.OptionsDelete(ctx->options);
    }
    if (ctx->model && ctx->api.ModelDelete) {
        ctx->api.ModelDelete(ctx->model);
    }
    if (ctx->api.handle) {
        dlclose(ctx->api.handle);
    }
    delete ctx;
}

void wd_mww_get_info(const WDMicroWakeWord *ctx, WDMicroWakeWordInfo *out_info) {
    if (ctx && out_info) {
        *out_info = ctx->info;
    }
}

int32_t wd_mww_reset(WDMicroWakeWord *ctx) {
    if (!ctx) return -1;
    ctx->pcm_pending_count = 0;
    ctx->accumulated_frames = 0;
    if (ctx->frontend_initialized) {
        FrontendReset(&ctx->frontend_state);
    }
    if (ctx->native_net) {
        wd_mixednet_reset(ctx->native_net);
        return 0;
    }
    // Note: TfLiteInterpreterResetVariableTensors zeroes raw bytes rather than restoring
    // quantized streaming CALL_ONCE initial states; recreate the interpreter from the
    // already-loaded model for exact bit-identical reset (matches pymicro-wakeword).
    return (ctx->model && ctx->options)
        ? (rebuild_interpreter_only(ctx, nullptr, 0) ? 0 : -1)
        : (build_interpreter(ctx, nullptr, 0) ? 0 : -1);
}

int32_t wd_mww_reset_model(WDMicroWakeWord *ctx) {
    if (!ctx) return -1;
    ctx->accumulated_frames = 0;
    if (ctx->native_net) {
        wd_mixednet_reset(ctx->native_net);
        return 0;
    }
    return (ctx->model && ctx->options)
        ? (rebuild_interpreter_only(ctx, nullptr, 0) ? 0 : -1)
        : (build_interpreter(ctx, nullptr, 0) ? 0 : -1);
}

int32_t wd_mww_process_pcm16(
    WDMicroWakeWord *ctx,
    const int16_t *samples,
    size_t sample_count,
    int32_t run_inference,
    float *out_probs,
    int32_t max_probs
) {
    if (!ctx || (!samples && sample_count > 0)) return 0;

    int32_t emitted = 0;
    size_t in_offset = 0;

    while (in_offset < sample_count || ctx->pcm_pending_count >= kSamplesPerChunk) {
        if (ctx->pcm_pending_count < kSamplesPerChunk) {
            const size_t space = (sizeof(ctx->pcm_pending) / sizeof(int16_t)) - ctx->pcm_pending_count;
            const size_t avail = sample_count - in_offset;
            const size_t take = avail < space ? avail : space;
            if (take > 0) {
                std::memcpy(ctx->pcm_pending + ctx->pcm_pending_count, samples + in_offset, take * sizeof(int16_t));
                ctx->pcm_pending_count += take;
                in_offset += take;
            }
            if (ctx->pcm_pending_count < kSamplesPerChunk) {
                break;
            }
        }

        size_t consumed = 0;
        while ((ctx->pcm_pending_count - consumed) >= kSamplesPerChunk) {
            size_t samples_read = 0;
            FrontendOutput fo = FrontendProcessSamples(
                &ctx->frontend_state,
                ctx->pcm_pending + consumed,
                kSamplesPerChunk,
                &samples_read
            );
            consumed += samples_read;
            if (samples_read == 0) {
                break;
            }
            if (fo.size != kFeatureSize || !run_inference) {
                continue;
            }

            const size_t row_off = static_cast<size_t>(ctx->accumulated_frames) * kFeatureSize;
            uint8_t *dst = ctx->quant_input.data() + row_off;
            const uint8_t *lut = ctx->quant_lut;
            for (size_t i = 0; i < kFeatureSize; ++i) {
                const uint16_t raw = fo.values[i];
                dst[i] = lut[raw < 1024 ? raw : 1023];
            }

            ctx->accumulated_frames += 1;
            if (ctx->accumulated_frames == ctx->info.stride) {
                ctx->accumulated_frames = 0;
                if (ctx->native_net) {
                    const float prob = wd_mixednet_invoke(
                        ctx->native_net,
                        reinterpret_cast<const int8_t *>(ctx->quant_input.data())
                    );
                    if (out_probs && emitted < max_probs) {
                        out_probs[emitted] = prob;
                    }
                    emitted += 1;
                } else {
                    ctx->api.TensorCopyFromBuffer(
                        ctx->input_tensor,
                        ctx->quant_input.data(),
                        ctx->quant_input.size()
                    );
                    if (ctx->api.InterpreterInvoke(ctx->interpreter) == kTfLiteOk) {
                        float prob = 0.0f;
                        if (ctx->info.output_type == kTfLiteInt8) {
                            int8_t raw = 0;
                            ctx->api.TensorCopyToBuffer(ctx->output_tensor, &raw, 1);
                            prob = (static_cast<float>(raw) - static_cast<float>(ctx->info.output_zero_point)) * ctx->info.output_scale;
                        } else {
                            uint8_t raw = 0;
                            ctx->api.TensorCopyToBuffer(ctx->output_tensor, &raw, 1);
                            prob = (static_cast<float>(raw) - static_cast<float>(ctx->info.output_zero_point)) * ctx->info.output_scale;
                        }
                        if (out_probs && emitted < max_probs) {
                            out_probs[emitted] = prob;
                        }
                        emitted += 1;
                    }
                }
            }
        }

        if (consumed > 0) {
            const size_t rem = ctx->pcm_pending_count - consumed;
            if (rem > 0) {
                std::memmove(ctx->pcm_pending, ctx->pcm_pending + consumed, rem * sizeof(int16_t));
            }
            ctx->pcm_pending_count = rem;
        }
    }

    if (!run_inference) {
        ctx->accumulated_frames = 0;
    }

    return emitted;
}

// ---------------- Lock-free SPSC ring buffer ----------------

struct WDRingBuffer {
    int16_t *storage = nullptr;
    uint32_t capacity = 0;
    uint32_t mask = 0;
    std::atomic<uint32_t> write_pos{0};
    std::atomic<uint32_t> read_pos{0};
};

WDRingBuffer *wd_ring_create(uint32_t capacity_pow2) {
    if (capacity_pow2 < 2 || (capacity_pow2 & (capacity_pow2 - 1)) != 0) {
        return nullptr;
    }
    auto *rb = new (std::nothrow) WDRingBuffer();
    if (!rb) return nullptr;
    rb->storage = static_cast<int16_t *>(std::calloc(capacity_pow2, sizeof(int16_t)));
    if (!rb->storage) {
        delete rb;
        return nullptr;
    }
    rb->capacity = capacity_pow2;
    rb->mask = capacity_pow2 - 1;
    return rb;
}

void wd_ring_destroy(WDRingBuffer *rb) {
    if (!rb) return;
    std::free(rb->storage);
    delete rb;
}

void wd_ring_clear(WDRingBuffer *rb) {
    if (!rb) return;
    rb->read_pos.store(0, std::memory_order_relaxed);
    rb->write_pos.store(0, std::memory_order_release);
}

uint32_t wd_ring_write(WDRingBuffer *rb, const int16_t *src, uint32_t count) {
    const uint32_t w = rb->write_pos.load(std::memory_order_relaxed);
    const uint32_t r = rb->read_pos.load(std::memory_order_acquire);
    const uint32_t free_space = rb->capacity - (w - r);
    const uint32_t n = count < free_space ? count : free_space;
    if (n == 0) return 0;

    const uint32_t first = rb->capacity - (w & rb->mask);
    const uint32_t part1 = n < first ? n : first;
    std::memcpy(rb->storage + (w & rb->mask), src, part1 * sizeof(int16_t));
    if (n > part1) {
        std::memcpy(rb->storage, src + part1, (n - part1) * sizeof(int16_t));
    }
    rb->write_pos.store(w + n, std::memory_order_release);
    return n;
}

uint32_t wd_ring_read(WDRingBuffer *rb, int16_t *dst, uint32_t max_count) {
    const uint32_t r = rb->read_pos.load(std::memory_order_relaxed);
    const uint32_t w = rb->write_pos.load(std::memory_order_acquire);
    const uint32_t avail = w - r;
    const uint32_t n = max_count < avail ? max_count : avail;
    if (n == 0) return 0;

    const uint32_t first = rb->capacity - (r & rb->mask);
    const uint32_t part1 = n < first ? n : first;
    std::memcpy(dst, rb->storage + (r & rb->mask), part1 * sizeof(int16_t));
    if (n > part1) {
        std::memcpy(dst + part1, rb->storage, (n - part1) * sizeof(int16_t));
    }
    rb->read_pos.store(r + n, std::memory_order_release);
    return n;
}

uint32_t wd_ring_available(const WDRingBuffer *rb) {
    const uint32_t r = rb->read_pos.load(std::memory_order_relaxed);
    const uint32_t w = rb->write_pos.load(std::memory_order_acquire);
    return w - r;
}

} // extern "C"
