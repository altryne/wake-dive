#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetches and verifies:
#   1. Vendor/lib/libtensorflowlite_c.dylib (darwin_arm64) from OHF-Voice/pymicro-wakeword (Apache-2.0)
#   2. (--refresh-frontend or if missing) TFLM microfrontend + kissfft C++ from rhasspy/pymicro-features (Apache-2.0)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYMICRO_WAKEWORD_SHA="84d474726fff2cf3fc9a1b36a61fbeaaf9d0b4d9"
DYLIB_SHA256="e77597b3710e43f58f1c37a9c8979a82901ed9f3a11de71e95f2154a4c9ce6d7"
PYMICRO_FEATURES_REF="v2.0.2"

LIB_DIR="$ROOT/Vendor/lib"
DYLIB="$LIB_DIR/libtensorflowlite_c.dylib"
mkdir -p "$LIB_DIR"

if [ ! -s "$DYLIB" ] || [ "${1:-}" = "--force" ]; then
  echo "Downloading libtensorflowlite_c.dylib (darwin_arm64) from OHF-Voice/pymicro-wakeword@${PYMICRO_WAKEWORD_SHA:0:8}..."
  URL="https://github.com/OHF-Voice/pymicro-wakeword/raw/${PYMICRO_WAKEWORD_SHA}/lib/darwin_arm64/libtensorflowlite_c.dylib"
  curl -fLsS -o "$DYLIB.tmp" "$URL"
  GOT_SHA="$(shasum -a 256 "$DYLIB.tmp" | awk '{print $1}')"
  if [ "$GOT_SHA" != "$DYLIB_SHA256" ]; then
    echo "ERROR: SHA-256 mismatch for libtensorflowlite_c.dylib (got $GOT_SHA, expected $DYLIB_SHA256)" >&2
    rm -f "$DYLIB.tmp"
    exit 1
  fi
  install_name_tool -id "@rpath/libtensorflowlite_c.dylib" "$DYLIB.tmp" 2>/dev/null || true
  mv "$DYLIB.tmp" "$DYLIB"
  chmod 755 "$DYLIB"
  echo "Verified & saved $DYLIB ($(wc -c < "$DYLIB" | tr -d ' ') bytes)"
else
  echo "Using cached $DYLIB"
fi

if [ ! -d "$ROOT/Vendor/CMicroFrontend/src/tensorflow" ] || [ "${1:-}" = "--refresh-frontend" ] || [ "${1:-}" = "--force" ]; then
  echo "Fetching TFLite Micro audio frontend C++ sources from rhasspy/pymicro-features (${PYMICRO_FEATURES_REF})..."
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  curl -fLsS -o "$TMP/pmf.tar.gz" "https://github.com/rhasspy/pymicro-features/archive/refs/tags/${PYMICRO_FEATURES_REF}.tar.gz"
  tar -xzf "$TMP/pmf.tar.gz" -C "$TMP"
  SRC="$(find "$TMP" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  DEST="$ROOT/Vendor/CMicroFrontend/src"
  rm -rf "$DEST/tensorflow" "$DEST/kissfft"
  mkdir -p "$DEST/tensorflow/lite/experimental/microfrontend/lib" "$DEST/kissfft/tools"
  cp "$SRC/tensorflow/lite/experimental/microfrontend/lib/"*.h "$DEST/tensorflow/lite/experimental/microfrontend/lib/"
  cp "$SRC/tensorflow/lite/experimental/microfrontend/lib/"*.cc "$DEST/tensorflow/lite/experimental/microfrontend/lib/"
  cp "$SRC/kissfft/"*.h "$SRC/kissfft/"*.cc "$DEST/kissfft/"
  cp "$SRC/kissfft/tools/"kiss_fftr.h "$SRC/kissfft/tools/"kiss_fftr.cc "$DEST/kissfft/tools/"
  rm -f "$DEST/tensorflow/lite/experimental/microfrontend/lib/"*_test.cc \
        "$DEST/tensorflow/lite/experimental/microfrontend/lib/"*_io.cc \
        "$DEST/tensorflow/lite/experimental/microfrontend/lib/"*_io.h \
        "$DEST/tensorflow/lite/experimental/microfrontend/lib/"*_main.cc \
        "$DEST/tensorflow/lite/experimental/microfrontend/lib/frontend_memmap_generator.cc"
  cp "$SRC/LICENSE" "$ROOT/Vendor/CMicroFrontend/LICENSE.pymicro-features" 2>/dev/null || true
  echo "Vendored microfrontend C++ into $DEST"
fi
