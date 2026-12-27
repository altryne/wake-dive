# AGENTS.md

Guide for coding agents working in `altryne/wake-dive` (public repo — never commit personal paths, usernames, emails, certificate hashes, Team IDs, LAN IPs, keys, `.p12`/`.cer`/`.key` files, `.env*`, or private audio).

## Repo Layout

Swift Package Manager project (`swift-tools-version: 5.9`, macOS 14+, Apple Silicon):

- `Vendor/CMicroFrontend/` — C++17 streaming audio frontend (`vDSP` FFT + TFLite Micro filterbank/PCAN) and direct ARM64 NEON `MixedNet` engine (`mixednet_neon.{h,cc}`) that parses `hey_skydive.tflite` without TFLite runtime.
- `Sources/WakeDiveCore/` — Core library: `AudioCapture`, `CoreAudioMonitor`, `DisplayMonitor`, `EnergyGate`, `FalsePositiveStore`, `MicroWakeWordEngine`, `KaldiFbank`, `SpeechVerifier`, `SpeakerVerifier`, `PeerCoordinator`, `PeerPairing`, `SkydiveTrigger`, `Settings`, `WakeDiveLog`.
- `Sources/WakeDive/` — Menu bar app (`LSUIElement`): `WakeDiveApp`, `WakeDiveController`, `SettingsView`, `AccessibilityHelperPanel`, `FalsePositivePanel`, `VoiceEnrollmentPanel`.
- `Sources/wakedive-cli/` — Offline benchmark, diagnostics, and Voice Match CLI (`bench`, `bench-mic`, `score`, `devices`, `trigger-status`, `inspect-skydive`, `probe-peers`, `voice-fetch`, `voice-embed`, `voice-compare`, `fbank-dump`, `false-positives`).
- `Tests/WakeDiveCoreTests/` — `XCTest` suite (ring buffer, energy gate, NEON vs TFLite parity, speech matcher, config migrations, display state, peer election, Skydive AX/cold-launch rules, Kaldi fbank, voiceprint persistence).
- `Models/` — Bundled `hey_skydive.{json,tflite}` (`60.9 KB` INT8) and `MODEL_CARD.md`. Optional Voice Match Core ML model is hosted separately on the `models-v1` GitHub release (not committed; `.mlpackage`/`.mlmodelc` are gitignored).
- `scripts/` — `build_app.sh`, `release.sh`, `fetch_deps.sh`, `WakeDive.entitlements`.
- `training/` — Reproducible CoreWeave `microWakeWord` v2 training scripts (keep `training/runs/` and `training/samples/` untracked).

## Testing & Building Locally

1. **Run unit tests** (requires full Xcode for `XCTest`; on Command Line Tools–only hosts, skip and state clearly that `swift test` could not run):
   ```bash
   swift test
   ```
2. **Build and install `/Applications/WakeDive.app`:**
   ```bash
   ./scripts/build_app.sh --install
   open /Applications/WakeDive.app
   ```
   - `build_app.sh` builds `WakeDive` and `wakedive-cli` separately (SwiftPM treats `--product` as single-valued) and locates binaries via `swift build -c release --show-bin-path` — do not hardcode `.build/release/`.
   - **CLT-only macOS 27+ hosts:** Leave `SDKROOT` unset. `build_app.sh` resolves the `MacOSX.sdk` symlink (`cd -P`) and automatically falls back to the newest `MacOSX26*.sdk` because CLT's macOS 27 SDK lacks `libSwiftUIMacros.dylib` (`StateMacro`).
   - `BUNDLE_TFLITE=1` bundles `libtensorflowlite_c.dylib` only for custom non-MixedNet `.tflite` models (default omits it so the app stays `~3.1 MB`).
   - If `Models/speaker_id.mlmodelc` or `.mlpackage` exists locally, `build_app.sh` bundles it; normally leave it absent so the app downloads and compiles it on demand via `MLModel.compileModel(at:)` (works without `xcrun coremlc` or Xcode).
   - **Always pass `CODESIGN_KEYCHAIN`** when signing with a certificate so `codesign` never touches unrelated keychains earlier in `security list-keychains`:
     ```bash
     CODESIGN_ID="Apple Development: …" \
     CODESIGN_KEYCHAIN=~/Library/Keychains/login.keychain-db \
     ./scripts/build_app.sh --install
     ```
   - List available identities with `security find-identity -v -p codesigning ~/Library/Keychains/login.keychain-db`.
   - Use `CODESIGN_ID=-` (ad-hoc) when a machine is locked/unattended or has no signing cert. Note that ad-hoc signing pins Accessibility TCC to `cdhash`, requiring remove (`−`) and re-add on every rebuild; reusing the same `Apple Development` cert preserves Accessibility automatically via its certificate-anchored designated requirement.
   - Verify after building: `codesign --verify --deep --strict /Applications/WakeDive.app`.

## Updating & Deploying Across Machines

- `main` is the source of truth. Develop, run `swift test`, commit, and push from the dev Mac; do not leave uncommitted source edits on secondary Macs.
- On each target Mac, fast-forward and rebuild with that machine's `Apple Development` identity (same cert it was already approved with):
  ```bash
  git pull --ff-only origin main
  unset SDKROOT
  CODESIGN_ID="<SHA-1 or CN>" CODESIGN_KEYCHAIN=~/Library/Keychains/login.keychain-db ./scripts/build_app.sh --install
  open /Applications/WakeDive.app
  ```
- Post-launch sanity checks:
  - `ps -eo pid,pcpu,rss,comm | grep '[W]akeDive'`
  - `lsof -nP -i UDP:47891` (multi-Mac peer coordinator socket)
  - `tail -n 10 ~/Library/Logs/WakeDive.log` (confirm `backend=neon-mixednet` and `Display state:`)
- Do **not** overwrite `/Applications/WakeDive.app` with a `Developer ID Application` build if it is already trusted under `Apple Development`, unless you intend to re-approve Accessibility once for the new designated requirement.
- When changing or adding persisted settings in `Sources/WakeDiveCore/Settings.swift`, bump `WakeDiveConfig.currentVersion` (currently `5`) and add a migration path + unit test.

## Cutting & Publishing a Release

Releases are built, signed, notarized, and published **locally** from the signing Mac (no `.p12` secrets stored in GitHub Actions; `.github/workflows/release.yml` is `workflow_dispatch`-only so pushing tags never triggers failing runs).

Prerequisites on the signing Mac:
- A valid `Developer ID Application` (G2 Sub-CA) certificate and private key in `~/Library/Keychains/login.keychain-db` (along with Apple's `Developer ID Certification Authority` G2 intermediate).
- A `notarytool` keychain profile (`xcrun notarytool store-credentials "wakedive-notary" --apple-id "<email>" --team-id "<team-id>"`).
- `gh` authenticated on the owning GitHub account (`repo` scope).

Run from a clean, pushed `main` (allow several minutes for Apple notarization of both `.zip` and `.dmg`):
```bash
git pull --ff-only origin main
unset SDKROOT
CODESIGN_KEYCHAIN=~/Library/Keychains/login.keychain-db \
NOTARY_PROFILE=wakedive-notary \
./scripts/release.sh <version> --publish
```

`scripts/release.sh` writes strictly under `build/` (leaving `/Applications/WakeDive.app` untouched), signs with Hardened Runtime + timestamp, notarizes and staples both the `.app` and `.dmg`, validates with `stapler` and `spctl`, writes basename `SHA256SUMS.txt`, and creates GitHub Release `v<version>` (becoming `Latest`).

After publishing:
1. Verify `gh release list` and check `curl -sIL` against the direct `.dmg` URL.
2. Update the direct `.dmg` link and version in `README.md`, commit, and push `main`.
3. Keep the `models-v1` release strictly for optional downloadable models (`--latest=false`). If updating the Voice Match archive, update `modelZipSHA256`, `modelZipBytes`, and `modelDownloadURL` in `Sources/WakeDiveCore/SpeakerVerifier.swift` plus `Models/MODEL_CARD.md`.

## Architecture & Invariants (Do Not Regress)

- **Zero idle bloat:** No repeating background timers. `NSPopoverDelegate` (`popoverWillShow`/`popoverDidClose`) controls `isMeterVisible` — never rely on SwiftUI `onDisappear` inside `NSPopover`. Keep `SpeechVerifier` and `SpeakerVerifier` lazy-loaded so they consume `0%` CPU until Stage 1 triggers.
- **Audio hot path:** Keep the AUHAL callback lock-free. Scale buffer frames by sample rate (`4096` @ 48 kHz, `1024` @ 16 kHz). Close the mic completely on sleep, display off/lock, inactive session, Skydive active, or other active mic apps (except ignored bundle IDs).
- **Skydive trigger safety (`SkydiveTrigger.swift`):**
  - Never send `⌘D` globally; always use `CGEvent.postToPid(pid)` after confirming Skydive has a visible window.
  - Poll **both** CoreAudio and AX voice UI (`skydive.nativeMic = 0` routes audio through `com.apple.replayd`, so `com.openai.sky.dive` stays absent from CoreAudio).
  - On cold launch (`Skydive.app` not running), release the mic first and do **not** send `⌃Space` while Skydive is booting — `SkydiveHelper` queues an `(aevt,rapp)` reopen event that toggles the fresh window closed and exits Skydive with status `0`. Only send `⌃Space` as a fallback if it stays hidden or exits.
  - Never broadcast LAN `ARMED`/`CLAIM` (or advertise `displayAvailable = true` to peers) when Accessibility permission is missing.
- **Idle time & Stage-2 fallback:** Read idle time via IOKit `IOHIDSystem.HIDIdleTime` (not `CGEventSource.secondsSinceLastEventType`). If `SFSpeechRecognizer` returns `.unavailable` (e.g., Dictation disabled), revert to `modelDefaultCutoff` (`0.96`) rather than accepting the `0.90` Stage-2 discount.
- **Voice Match (`SpeakerVerifier.swift`):** Run Core ML on `.cpuOnly` in parallel with `SpeechVerifier`, fail closed on mismatch or inference error, verify exact SHA-256 before compiling, and write `~/Library/Application Support/WakeDive/voiceprint.json` with `0600` permissions.

## Docs & Privacy Conventions

- `README.md`: short, human, focused on the hands-free premise, low resource use, and protection — no research dumps and **no em dashes (`—`)**. Keep the CoreWeave GPU thanks, the plain `[The Forge](https://thursdai.news/forge)` link (no promo copy), the non-commercial notice for `Models/hey_skydive.tflite`, and the OpenAI non-affiliation line.
- Keep P-core vs E-core and engine-only vs live-mic benchmark figures clearly separated and backed by `Models/MODEL_CARD.md`.
- Always clearly distinguish what was verified offline/via CLI from interactive macOS checks (live mic wake, Accessibility, Skydive UI).
