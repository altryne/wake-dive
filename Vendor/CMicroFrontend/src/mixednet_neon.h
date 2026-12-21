#ifndef WAKE_DIVE_MIXEDNET_NEON_H
#define WAKE_DIVE_MIXEDNET_NEON_H

#include <stddef.h>
#include <stdint.h>

struct WDMixedNet;

struct WDMixedNetInfo {
    int32_t stride;
    int32_t feature_size;
    float input_scale;
    int32_t input_zero_point;
    float output_scale;
    int32_t output_zero_point;
};

// Parses a microWakeWord v2 quantized streaming MixedNet `.tflite` FlatBuffer directly
// without libtensorflowlite_c. Returns nullptr if the file does not match the supported
// MixedNet streaming topology (caller can then fall back to libtensorflowlite_c).
WDMixedNet *wd_mixednet_load(const char *model_path, WDMixedNetInfo *out_info);

void wd_mixednet_destroy(WDMixedNet *net);

// Instant zero-allocation reset restoring exact CALL_ONCE initial streaming states.
void wd_mixednet_reset(WDMixedNet *net);

// Runs one streaming step on `stride * feature_size` quantized INT8 features.
// Returns dequantized wake probability in [0, 1].
float wd_mixednet_invoke(WDMixedNet *net, const int8_t *input_int8);

#endif // WAKE_DIVE_MIXEDNET_NEON_H
