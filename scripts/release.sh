#!/usr/bin/env bash
set -euo pipefail

# Build, Developer ID sign, notarize, staple, and package WakeDive into a .dmg and .zip.
#
# Prerequisites (one-time):
#   1. "Developer ID Application" certificate installed in your login keychain
#      (Xcode -> Settings -> Accounts -> Manage Certificates -> + -> Developer ID Application).
#   2. A notarytool keychain profile (default name: "wakedive-notary"):
#        xcrun notarytool store-credentials "wakedive-notary" \
#          --apple-id "you@example.com" \
#          --team-id "YOUR_TEAM_ID" \
#          --password "xxxx-xxxx-xxxx-xxxx"   # app-specific password from account.apple.com
#
# Usage:
#   ./scripts/release.sh [version] [--publish]
#   VERSION=0.5.0 NOTARY_PROFILE=wakedive-notary ./scripts/release.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${VERSION:-0.5.0}"
PUBLISH=0
for arg in "$@"; do
  case "$arg" in
    --publish) PUBLISH=1 ;;
    *) VERSION="$arg" ;;
  esac
done

NOTARY_PROFILE="${NOTARY_PROFILE:-wakedive-notary}"
CODESIGN_ID="${CODESIGN_ID:-}"
CODESIGN_KEYCHAIN="${CODESIGN_KEYCHAIN:-}"

KC_FIND=()
KC_SIGN=()
if [ -n "$CODESIGN_KEYCHAIN" ]; then
  KC_FIND=("$CODESIGN_KEYCHAIN")
  KC_SIGN=(--keychain "$CODESIGN_KEYCHAIN")
fi

if [ -z "$CODESIGN_ID" ]; then
  CODESIGN_ID="$(security find-identity -v -p codesigning "${KC_FIND[@]}" | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -n 1)"
fi
if [ -z "$CODESIGN_ID" ]; then
  echo "ERROR: No 'Developer ID Application' certificate found in keychain." >&2
  echo "Open Xcode -> Settings -> Accounts -> Manage Certificates -> + -> Developer ID Application," >&2
  echo "or pass CODESIGN_ID explicitly." >&2
  exit 1
fi

echo "=== Building & signing WakeDive ${VERSION} ==="
echo "Identity: $CODESIGN_ID"
VERSION="$VERSION" CODESIGN_ID="$CODESIGN_ID" CODESIGN_KEYCHAIN="$CODESIGN_KEYCHAIN" "$ROOT/scripts/build_app.sh"

APP_DIR="$ROOT/build/WakeDive.app"
OUT_DIR="$ROOT/build"
SUBMIT_ZIP="$OUT_DIR/WakeDive-${VERSION}-arm64-submit.zip"
FINAL_ZIP="$OUT_DIR/WakeDive-${VERSION}-arm64.zip"
FINAL_DMG="$OUT_DIR/WakeDive-${VERSION}-arm64.dmg"

echo "=== Verifying code signature ==="
codesign --verify --deep --strict --verbose=2 "$APP_DIR"

echo "=== Submitting to Apple notarization (profile: ${NOTARY_PROFILE}) ==="
rm -f "$SUBMIT_ZIP" "$FINAL_ZIP" "$FINAL_DMG"
ditto -c -k --keepParent "$APP_DIR" "$SUBMIT_ZIP"
xcrun notarytool submit "$SUBMIT_ZIP" --keychain-profile "$NOTARY_PROFILE" --wait
rm -f "$SUBMIT_ZIP"

echo "=== Stapling notarization ticket ==="
xcrun stapler staple "$APP_DIR"
xcrun stapler validate "$APP_DIR"
spctl -a -vvv -t execute "$APP_DIR"

echo "=== Packaging final zip & dmg ==="
ditto -c -k --keepParent "$APP_DIR" "$FINAL_ZIP"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R "$APP_DIR" "$STAGE/WakeDive.app"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "Wake Dive" -srcfolder "$STAGE" -ov -format UDZO "$FINAL_DMG" >/dev/null
codesign --force --timestamp "${KC_SIGN[@]}" --sign "$CODESIGN_ID" "$FINAL_DMG"
xcrun notarytool submit "$FINAL_DMG" --keychain-profile "$NOTARY_PROFILE" --wait
xcrun stapler staple "$FINAL_DMG"
xcrun stapler validate "$FINAL_DMG"

echo "=== Release artifacts ==="
ls -lh "$FINAL_DMG" "$FINAL_ZIP"
(cd "$OUT_DIR" && shasum -a 256 "$(basename "$FINAL_DMG")" "$(basename "$FINAL_ZIP")") > "$OUT_DIR/SHA256SUMS.txt"
cat "$OUT_DIR/SHA256SUMS.txt"

if [ "$PUBLISH" -eq 1 ]; then
  TAG="v${VERSION}"
  echo "=== Publishing GitHub Release ${TAG} ==="
  gh release create "$TAG" "$FINAL_DMG" "$FINAL_ZIP" "$OUT_DIR/SHA256SUMS.txt" \
    --title "Wake Dive ${TAG}" \
    --notes "Signed and notarized Apple Silicon build (macOS 14.0+). Download the \`.dmg\`, drag **Wake Dive** to **Applications**, and launch."
fi
