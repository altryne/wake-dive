#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="WakeDive"
BUNDLE_ID="com.altryne.wakedive"
VERSION="${VERSION:-0.1.0}"
OUT_DIR="$ROOT/build"
APP_DIR="$OUT_DIR/${APP_NAME}.app"
CODESIGN_ID="${CODESIGN_ID:--}"
CODESIGN_KEYCHAIN="${CODESIGN_KEYCHAIN:-}"
BUNDLE_TFLITE="${BUNDLE_TFLITE:-0}"

cd "$ROOT"

if [ "$BUNDLE_TFLITE" = "1" ] && [ ! -s "$ROOT/Vendor/lib/libtensorflowlite_c.dylib" ]; then
  "$ROOT/scripts/fetch_deps.sh"
fi

# On Command-Line-Tools-only macOS 27+ hosts (no Xcode), MacOSX27*.sdk declares SwiftUI.State
# as an external macro whose SwiftUIMacros plugin isn't bundled with CLT. Fall back cleanly to
# the newest CLT-bundled MacOSX26*.sdk when SDKROOT isn't explicitly set.
if [ -z "${SDKROOT:-}" ]; then
  CLT_SDKS="/Library/Developer/CommandLineTools/SDKs"
  ACTIVE_SDK="$(xcrun --show-sdk-path 2>/dev/null || true)"
  if [ -n "$ACTIVE_SDK" ]; then
    ACTIVE_SDK="$(cd -P "$ACTIVE_SDK" 2>/dev/null && pwd || echo "$ACTIVE_SDK")"
  fi
  if [[ "$ACTIVE_SDK" == "$CLT_SDKS"/MacOSX27*.sdk ]] && [ ! -f "/Library/Developer/CommandLineTools/usr/lib/swift/host/plugins/libSwiftUIMacros.dylib" ]; then
    FALLBACK_SDK="$(ls -d "$CLT_SDKS"/MacOSX26*.sdk 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "$FALLBACK_SDK" ]; then
      echo "CLT-only macOS 27 SDK lacks SwiftUIMacros; using $FALLBACK_SDK"
      export SDKROOT="$FALLBACK_SDK"
    fi
  fi
fi

echo "Building release Swift binaries..."
# Build each product separately — SwiftPM treats --product as single-valued!
swift build -c release --product WakeDive
swift build -c release --product wakedive-cli

BIN_DIR="$(swift build -c release --show-bin-path)"
BIN="$BIN_DIR/WakeDive"
if [ ! -x "$BIN" ]; then
  BIN="$ROOT/.build/release/WakeDive"
fi
echo "Using WakeDive binary: $BIN ($(stat -f '%Sm' "$BIN"), $(wc -c < "$BIN" | tr -d ' ') bytes)"

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Frameworks" "$APP_DIR/Contents/Resources/Models"

cp "$BIN" "$APP_DIR/Contents/MacOS/$APP_NAME"
if [ "$BUNDLE_TFLITE" = "1" ] && [ -s "$ROOT/Vendor/lib/libtensorflowlite_c.dylib" ]; then
  cp "$ROOT/Vendor/lib/libtensorflowlite_c.dylib" "$APP_DIR/Contents/Frameworks/"
  chmod 755 "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib"
fi

if [ -f "$ROOT/Models/hey_skydive.json" ] && [ -f "$ROOT/Models/hey_skydive.tflite" ]; then
  cp "$ROOT/Models/hey_skydive.json" "$ROOT/Models/hey_skydive.tflite" "$APP_DIR/Contents/Resources/Models/"
else
  echo "WARNING: Models/hey_skydive.{json,tflite} not found; app will require selecting a custom model."
fi

# Optionally bundle the Voice Match Core ML model if pre-fetched locally (default stays ~3.1 MB;
# otherwise Wake Dive downloads & compiles it once on-demand when the user sets up Voice Match).
if [ -d "$ROOT/Models/speaker_id.mlmodelc" ]; then
  cp -R "$ROOT/Models/speaker_id.mlmodelc" "$APP_DIR/Contents/Resources/Models/"
elif [ -d "$ROOT/Models/speaker_id.mlpackage" ]; then
  cp -R "$ROOT/Models/speaker_id.mlpackage" "$APP_DIR/Contents/Resources/Models/"
fi

# Generate AppIcon.icns from assets/icon.png (preferred) or assets/icon.svg if iconutil is available
if command -v iconutil >/dev/null 2>&1; then
  TMP_ICON="$(mktemp -d)"
  trap 'rm -rf "$TMP_ICON"' EXIT
  SRC_PNG=""
  if [ -f "$ROOT/assets/icon.png" ]; then
    SRC_PNG="$ROOT/assets/icon.png"
  elif [ -f "$ROOT/assets/icon.svg" ] && qlmanage -t -s 1024 -o "$TMP_ICON" "$ROOT/assets/icon.svg" >/dev/null 2>&1 && [ -f "$TMP_ICON/icon.svg.png" ]; then
    SRC_PNG="$TMP_ICON/icon.svg.png"
  fi
  if [ -n "$SRC_PNG" ]; then
    ICONSET="$TMP_ICON/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
      sips -z $sz $sz "$SRC_PNG" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null 2>&1
      sips -z $((sz*2)) $((sz*2)) "$SRC_PNG" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null 2>&1
    done
    iconutil -c icns "$ICONSET" -o "$APP_DIR/Contents/Resources/AppIcon.icns" >/dev/null 2>&1 || true
  fi
fi

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>Wake Dive</string>
  <key>CFBundleExecutable</key>
  <string>${APP_NAME}</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>${BUNDLE_ID}</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Wake Dive</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Wake Dive listens locally for the "Hey Skydive" wake word to open Skydive in voice mode. Audio never leaves your Mac.</string>
  <key>NSSpeechRecognitionUsageDescription</key>
  <string>Wake Dive optionally double-checks detected wake words using Apple's on-device speech recognition to eliminate false triggers. Audio never leaves your Mac.</string>
  <key>NSLocalNetworkUsageDescription</key>
  <string>Wake Dive checks for other Macs running Wake Dive on your local network so only one opens Skydive when multiple displays are awake.</string>
</dict>
</plist>
PLIST

# Sign dylib (if bundled) first, then app bundle.
# Pass CODESIGN_KEYCHAIN=~/Library/Keychains/login.keychain-db to target a specific keychain.
KC_ARGS=()
if [ -n "$CODESIGN_KEYCHAIN" ]; then
  KC_ARGS=(--keychain "$CODESIGN_KEYCHAIN")
fi
if [ "$CODESIGN_ID" = "-" ]; then
  if [ -f "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib" ]; then
    codesign --force --sign - "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib"
  fi
  codesign --force --entitlements "$ROOT/scripts/WakeDive.entitlements" --sign - "$APP_DIR"
else
  if [ -f "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib" ]; then
    codesign --force --options runtime --timestamp "${KC_ARGS[@]}" --sign "$CODESIGN_ID" "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib"
  fi
  codesign --force --options runtime --timestamp "${KC_ARGS[@]}" --entitlements "$ROOT/scripts/WakeDive.entitlements" --sign "$CODESIGN_ID" "$APP_DIR"
fi

echo "Built $APP_DIR ($(du -sh "$APP_DIR" | awk '{print $1}'))"

if [ "${1:-}" = "--install" ]; then
  DEST="/Applications/${APP_NAME}.app"
  echo "Installing to $DEST..."
  pkill -x "$APP_NAME" 2>/dev/null || true
  rm -rf "$DEST"
  cp -R "$APP_DIR" "$DEST"
  echo "Installed $DEST"
fi
