# Wake Dive 0.5 for Windows

Extract the entire ZIP and run **WakeDive.exe**. Quit older copies from their tray icons first. Closing or minimizing the settings window leaves the waveform icon in the notification area. Click the icon to reopen it. Right-click for pause, manual voice, settings or quit.

## Teach it your voice

1. Choose your microphone. Click **Train my voice** and say "Hey Skydive" once. Wait for the saved count to increase.
2. Click **Train again** for two more samples. Use your normal speaking voice at your usual distance. You can add more samples later. Use **Delete** to remove the local profile.
3. Select **Test locally**, then **Start listening** to check your voice without opening Skydive. With three saved samples and Voice Match on, failed checks block the wake. Before enrollment, local testing checks only the wake phrase.
4. Select **Voice + screen sharing** for hands-free activation. Click **Start listening** and approve the Windows elevation prompt with your own account. If a different administrator is required, the tray stays paused with your settings intact. You can still use **Open Skydive only** or **Test locally**. End the voice session in Skydive itself.

**Require Voice Match** defaults to on. Automatic Skydive activation is blocked until three samples are saved. Missing or unusable model data and failed checks block activation. Each additional sample must match the existing profile. Raising the match threshold makes acceptance stricter. The wake threshold controls phrase detection separately. Lowering it increases sensitivity. Similar words, including "Hey Sky Drive", can trigger detection.

Voice matching can reject your voice or accept someone else. A recording of you can also trigger it. This is a convenience feature, not authentication. **Wake Skydive** is an explicit manual action that bypasses speech checks and starts voice with screen sharing. Turning Voice Match off allows anyone nearby to say the phrase.

## What stays local

The listener processes 16 kHz mono audio in memory and keeps up to two seconds of recent samples for verification. It stores the count and combined speaker embedding under the signed-in user's Windows DPAPI protection in HKCU\Software\WakeDive. It saves no audio files. Mac and PC profiles stay separate. After activation, Skydive handles microphone and screen sharing.

## Pair your computers

Install 0.5.1 on both devices. Pause listening, enable **Coordinate on my network**, then select **New key** on just one computer. Transfer the copied key privately and use **Paste key** on the others. Clear clipboard history after pairing. On Mac the controls are under **Power & Advanced**. Resume listening. Replacing the group key requires pairing again.

Wake Dive protects the key with Windows DPAPI. WDV2 uses HMAC-SHA256 on UDP port 47891. Only devices with the group key can participate. Older unsigned packets, duplicates and messages more than five seconds from the local clock are ignored. Keep system clocks synchronized. Device IDs, recent activity times, audio levels and status are visible to others on your network. No audio, voiceprints, keystrokes or mouse coordinates are sent.

## Operating the tray

Right-click the tray icon and open **Listening history** to see the last eight status changes, newest first. Times are local (MM/DD, 24-hour clock). This history holds only times and status messages in memory and disappears when Wake Dive quits.

For a one-shot check, quit any running copy and launch `WakeDive.exe test-local`. The panel listens for up to 45 seconds or one detection, then releases the microphone and restores the selected action. This check never starts Skydive or saves a training sample. With three enrolled samples and Voice Match enabled it also checks the speaker.

- The app starts paused. Click **Pause listening** before changing devices or enrollment. The meter shows live input while listening. The listener waits when another app is recording or the desktop is locked.
- If the tray says **Skydive has the mic**, end voice mode in Skydive. If the conversation already ended, quit Skydive to release the microphone. Wake Dive checks again every second. It also waits while the PC is locked or another app is recording.
- If your microphone disconnects, normal listening retries every three seconds. To switch inputs, pause listening first. Training and one-shot tests stop on device errors.
- **Resume when the mic is free** returns to listening after an automatic wake, even if the handoff was interrupted. With it off, a wake leaves Wake Dive paused. **Start paused at sign-in** adds a current-user Run entry.
- Voice mode uses a standard Windows administrator prompt to match Skydive on this PC. The elevated instance stays elevated until quit. Wake Dive checks the installed package, executable, foreground window and mic state before sending Ctrl+D once. Avoid changing focus during that handoff. Microphone ownership confirms capture only.
- If two inputs share a name, choose the one with the matching endpoint suffix. If you chose a specific microphone before 0.5.1, select it again once after upgrading. Windows default needs no changes. On small displays, scroll the panel to reach the bottom controls.

## Build from source

Use Blood 0.0.21, Visual Studio Build Tools, and the Windows SDK on x64 Windows. Voice Match uses the Windows System32 ONNX Runtime API version 17 or later. The build fetches the pinned CAM++ weights and verifies their SHA-256. Both model files must stay beside WakeDive.exe.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\0.5.1\WakeDive-cli.exe probe
.\build\0.5.1\WakeDive-cli.exe speaker-check
```

The build checks native controls and tray callbacks, a loopback UDP probe, a synthetic numerical model input and Blood tests without recording. The CLI also supports detect, score FILE.pcm and compare A.pcm B.pcm for raw mono 16 kHz signed PCM16. Compare uses 0.3 to 2 second clips. It neither reads nor writes your enrolled profile.

The shared Blood package owns framing, FFT, MixedNet, detection, speaker features, cosine scoring and peer election. Windows owns the controls, capture, settings storage, ONNX API, Winsock and Skydive activation. The Swift menu bar uses Core Audio, Core ML and native macOS services. Apple speech double-checking, the optional energy gate, per-microphone enrollment groups and display-off handling are still Mac-specific.

The wake model is restricted to personal, non-commercial use. See MODEL_CARD.md, THIRD_PARTY.md and LICENSE.
