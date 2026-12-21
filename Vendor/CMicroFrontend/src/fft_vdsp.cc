// Apple Accelerate (vDSP) drop-in replacement for TFLite Micro's scalar fixed-point
// KissFFT wrapper (fft.cc / fft_util.cc). Matches kiss_fftr(FIXED_POINT=16) scaling
// (1 / fft_size) while running ~6-10x faster on Apple Silicon E-cores and P-cores.

#include "tensorflow/lite/experimental/microfrontend/lib/fft.h"
#include "tensorflow/lite/experimental/microfrontend/lib/fft_util.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

struct VdspFftScratch {
  vDSP_Length log2n;
  FFTSetup setup;
  float* time_buf;
  float* real_buf;
  float* imag_buf;
  float inv_two_n;
};

}  // namespace

int FftPopulateState(struct FftState* state, size_t input_size) {
  state->input_size = input_size;
  state->fft_size = 1;
  vDSP_Length log2n = 0;
  while (state->fft_size < state->input_size) {
    state->fft_size <<= 1;
    log2n += 1;
  }

  state->input = reinterpret_cast<int16_t*>(
      calloc(state->fft_size, sizeof(*state->input)));
  if (state->input == nullptr) {
    fprintf(stderr, "Failed to alloc fft input buffer\n");
    return 0;
  }

  state->output = reinterpret_cast<complex_int16_t*>(
      calloc((state->fft_size / 2 + 1) * 2, sizeof(*state->output)));
  if (state->output == nullptr) {
    free(state->input);
    state->input = nullptr;
    fprintf(stderr, "Failed to alloc fft output buffer\n");
    return 0;
  }

  auto* sc = reinterpret_cast<VdspFftScratch*>(calloc(1, sizeof(VdspFftScratch)));
  if (sc == nullptr) {
    free(state->input);
    free(state->output);
    state->input = nullptr;
    state->output = nullptr;
    return 0;
  }

  sc->log2n = log2n;
  sc->setup = vDSP_create_fftsetup(log2n, kFFTRadix2);
  sc->time_buf = reinterpret_cast<float*>(calloc(state->fft_size, sizeof(float)));
  sc->real_buf = reinterpret_cast<float*>(calloc(state->fft_size / 2, sizeof(float)));
  sc->imag_buf = reinterpret_cast<float*>(calloc(state->fft_size / 2, sizeof(float)));
  // vDSP_fft_zrip returns 2 * DFT; kiss_fftr(FIXED_POINT=16) returns DFT / fft_size.
  sc->inv_two_n = 1.0f / static_cast<float>(2 * state->fft_size);

  if (!sc->setup || !sc->time_buf || !sc->real_buf || !sc->imag_buf) {
    if (sc->setup) vDSP_destroy_fftsetup(sc->setup);
    free(sc->time_buf);
    free(sc->real_buf);
    free(sc->imag_buf);
    free(sc);
    free(state->input);
    free(state->output);
    state->input = nullptr;
    state->output = nullptr;
    return 0;
  }

  state->scratch = sc;
  state->scratch_size = sizeof(VdspFftScratch);
  return 1;
}

void FftFreeStateContents(struct FftState* state) {
  if (state->scratch) {
    auto* sc = reinterpret_cast<VdspFftScratch*>(state->scratch);
    if (sc->setup) vDSP_destroy_fftsetup(sc->setup);
    free(sc->time_buf);
    free(sc->real_buf);
    free(sc->imag_buf);
    free(sc);
    state->scratch = nullptr;
  }
  free(state->input);
  free(state->output);
  state->input = nullptr;
  state->output = nullptr;
}

void FftCompute(struct FftState* state, const int16_t* input,
                int input_scale_shift) {
  auto* sc = reinterpret_cast<VdspFftScratch*>(state->scratch);
  const size_t input_size = state->input_size;
  const size_t fft_size = state->fft_size;
  const size_t half = fft_size / 2;

  vDSP_vflt16(input, 1, sc->time_buf, 1, static_cast<vDSP_Length>(input_size));
  if (fft_size > input_size) {
    memset(sc->time_buf + input_size, 0, (fft_size - input_size) * sizeof(float));
  }

  DSPSplitComplex split{sc->real_buf, sc->imag_buf};
  vDSP_ctoz(reinterpret_cast<const DSPComplex*>(sc->time_buf), 2, &split, 1,
            static_cast<vDSP_Length>(half));
  vDSP_fft_zrip(sc->setup, &split, 1, sc->log2n, kFFTDirection_Forward);

  float scale = ldexpf(sc->inv_two_n, input_scale_shift);
  vDSP_vsmul(sc->real_buf, 1, &scale, sc->real_buf, 1, static_cast<vDSP_Length>(half));
  vDSP_vsmul(sc->imag_buf, 1, &scale, sc->imag_buf, 1, static_cast<vDSP_Length>(half));

  // Clamp to int16 range and interleave into complex_int16_t output.
  float lo = -32768.0f;
  float hi = 32767.0f;
  vDSP_vclip(sc->real_buf, 1, &lo, &hi, sc->real_buf, 1, static_cast<vDSP_Length>(half));
  vDSP_vclip(sc->imag_buf, 1, &lo, &hi, sc->imag_buf, 1, static_cast<vDSP_Length>(half));

  auto* out_i16 = reinterpret_cast<int16_t*>(state->output);
  vDSP_vfixr16(sc->real_buf, 1, out_i16, 2, static_cast<vDSP_Length>(half));
  vDSP_vfixr16(sc->imag_buf, 1, out_i16 + 1, 2, static_cast<vDSP_Length>(half));

  // vDSP packs Re(X[N/2]) into imagp[0]; Im(X[0]) = Im(X[N/2]) = 0 for real inputs.
  state->output[half].real = state->output[0].imag;
  state->output[half].imag = 0;
  state->output[0].imag = 0;
}

void FftInit(struct FftState* state) {
  (void)state;
}

void FftReset(struct FftState* state) {
  memset(state->input, 0, state->fft_size * sizeof(*state->input));
  memset(state->output, 0, (state->fft_size / 2 + 1) * sizeof(*state->output));
}
