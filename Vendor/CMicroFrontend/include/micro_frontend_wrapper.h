#ifndef WAKE_DIVE_MICRO_FRONTEND_H
#define WAKE_DIVE_MICRO_FRONTEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WDMicroWakeWord WDMicroWakeWord;

typedef struct WDMicroWakeWordInfo {
    int32_t stride;
    int32_t feature_size;
    int32_t input_type;   // 3 = uint8, 9 = int8
    int32_t output_type;  // 3 = uint8, 9 = int8
    int32_t using_native_neon; // 1 = direct NEON MixedNet, 0 = libtensorflowlite_c
    float input_scale;
    int32_t input_zero_point;
    float output_scale;
    int32_t output_zero_point;
} WDMicroWakeWordInfo;

// Loads model_path using the built-in NEON MixedNet engine when compatible (no dylib
// needed), or falls back to libtensorflowlite_c at dylib_path (if provided and non-empty).
// Initializes the TFLite Micro audio frontend + streaming model state.
// Returns NULL on failure and writes a human-readable message into err_buf (if provided).
WDMicroWakeWord *wd_mww_create(
    const char *dylib_path,
    const char *model_path,
    int32_t num_threads,
    char *err_buf,
    size_t err_buf_len
);

void wd_mww_destroy(WDMicroWakeWord *ctx);

void wd_mww_get_info(const WDMicroWakeWord *ctx, WDMicroWakeWordInfo *out_info);

// Resets audio frontend state, buffered samples, feature accumulation buffer,
// and streaming model variable tensors (or reloads interpreter if needed).
int32_t wd_mww_reset(WDMicroWakeWord *ctx);

// Feeds 16 kHz mono signed 16-bit PCM samples.
// For each stride-step inference executed, appends the raw dequantized probability [0, 1]
// to out_probs (up to max_probs).
// Returns total number of inferences executed (may exceed max_probs if truncated).
// If run_inference == 0, updates only the audio frontend (keeps PCAN/noise reduction warm)
// and discards feature frames without invoking TFLite.
int32_t wd_mww_process_pcm16(
    WDMicroWakeWord *ctx,
    const int16_t *samples,
    size_t sample_count,
    int32_t run_inference,
    float *out_probs,
    int32_t max_probs
);

// Resets only the streaming model variable tensors (keeps PCAN audio frontend warm).
int32_t wd_mww_reset_model(WDMicroWakeWord *ctx);

// Fast lock-free single-producer single-consumer (SPSC) ring buffer for Int16 samples.
// Safe for CoreAudio real-time IOProc (producer) -> background QoS dispatch queue (consumer).
typedef struct WDRingBuffer WDRingBuffer;

WDRingBuffer *wd_ring_create(uint32_t capacity_pow2);
void wd_ring_destroy(WDRingBuffer *rb);
void wd_ring_clear(WDRingBuffer *rb);
uint32_t wd_ring_write(WDRingBuffer *rb, const int16_t *src, uint32_t count);
uint32_t wd_ring_read(WDRingBuffer *rb, int16_t *dst, uint32_t max_count);
uint32_t wd_ring_available(const WDRingBuffer *rb);

#ifdef __cplusplus
}
#endif

#endif // WAKE_DIVE_MICRO_FRONTEND_H
