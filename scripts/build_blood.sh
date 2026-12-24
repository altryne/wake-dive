#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
export MACOSX_DEPLOYMENT_TARGET=14.0
blood build wake --release --emit staticlib --emit-header build/wake.h -o build/libwake.a
