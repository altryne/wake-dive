#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="WakeDive"
BUNDLE_ID="com.altryne.wakedive"
VERSION="${VERSION:-0.1.0}"
OUT_DIR="$ROOT/build"
APP_DIR="$OUT_DIR/${APP_NAME}.app"
CODESIGN_ID="${CODESIGN_ID:--}"

cd "$ROOT"

if [ ! -s "$ROOT/Vendor/lib/libtensorflowlite_c.dylib" ]; then
  "$ROOT/scripts/fetch_deps.sh"
fi

echo "Building release Swift binaries..."
swift build -c release --product WakeDive --product wakedive-cli

BIN="$ROOT/.build/release/WakeDive"
if [ ! -x "$BIN" ]; then
  BIN="$(swift build -c release --show-bin-path)/WakeDive"
fi

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Frameworks" "$APP_DIR/Contents/Resources/Models"

cp "$BIN" "$APP_DIR/Contents/MacOS/$APP_NAME"
cp "$ROOT/Vendor/lib/libtensorflowlite_c.dylib" "$APP_DIR/Contents/Frameworks/"
chmod 755 "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib"

if [ -f "$ROOT/Models/hey_skydive.json" ] && [ -f "$ROOT/Models/hey_skydive.tflite" ]; then
  cp "$ROOT/Models/hey_skydive.json" "$ROOT/Models/hey_skydive.tflite" "$APP_DIR/Contents/Resources/Models/"
else
  echo "WARNING: Models/hey_skydive.{json,tflite} not found; app will require selecting a custom model."
fi

# Generate AppIcon.icns from assets/icon.svg if qlmanage/sips/iconutil are available
if [ -f "$ROOT/assets/icon.svg" ] && command -v iconutil >/dev/null 2>&1; then
  TMP_ICON="$(mktemp -d)"
  trap 'rm -rf "$TMP_ICON"' EXIT
  if qlmanage -t -s 1024 -o "$TMP_ICON" "$ROOT/assets/icon.svg" >/dev/null 2>&1 && [ -f "$TMP_ICON/icon.svg.png" ]; then
    ICONSET="$TMP_ICON/AppIcon.iconset"
    mkdir -p "$ICONSET"
    for sz in 16 32 128 256 512; do
      sips -z $sz $sz "$TMP_ICON/icon.svg.png" --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null 2>&1
      sips -z $((sz*2)) $((sz*2)) "$TMP_ICON/icon.svg.png" --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null 2>&1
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
</dict>
</plist>
PLIST

# Sign dylib first, then app bundle
codesign --force --sign "$CODESIGN_ID" "$APP_DIR/Contents/Frameworks/libtensorflowlite_c.dylib"
codesign --force --sign "$CODESIGN_ID" "$APP_DIR"

echo "Built $APP_DIR ($(du -sh "$APP_DIR" | awk '{print $1}'))"

if [ "${1:-}" = "--install" ]; then
  DEST="/Applications/${APP_NAME}.app"
  echo "Installing to $DEST..."
  pkill -x "$APP_NAME" 2>/dev/null || true
  rm -rf "$DEST"
  cp -R "$APP_DIR" "$DEST"
  echo "Installed $DEST"
fi
