# Wake Dive 0.5 for Windows

Extract the entire ZIP and run **WakeDive.exe**. Quit older copies from their tray icons first. Closing or minimizing the settings window leaves the waveform icon in the notification area. Click the icon to reopen it. Right-click for pause, manual voice, settings or quit.

## Teach it your voice

1. Choose your microphone. Click **Train my voice** and say "Hey Skydive" once. Wait for the saved count to increase.
2. Click **Train again** for two more samples. Use your normal speaking voice at your usual distance. You can add more samples later. Use **Delete** to remove the local profile.
3. Select **Test locally**, then **Start listening** to check your voice without opening Skydive. With three saved samples and Voice Match on, failed checks block the wake. Before enrollment, local testing checks only the wake phrase.
4. Select **Voice + screen sharing** for hands-free activation. Click **Start listening** and approve the Windows elevation prompt. End the voice session in Skydive itself.

**Require Voice Match** defaults to on. Automatic Skydive activation is blocked until three samples are saved. Missing or unusable model data and failed checks block activation. Each additional sample must match the existing profile. Raising the match threshold makes acceptance stricter. The wake threshold controls phrase detection separately. Lowering it increases sensitivity. Similar words, including "Hey Sky Drive", can trigger detection.

Voice matching can reject your voice or accept someone else. A recording of you can also trigger it. This is a convenience feature, not authentication. **Wake Skydive** is an explicit manual action that bypasses speech checks and starts voice with screen sharing. Turning Voice Match off allows anyone nearby to say the phrase.

## What stays local

The listener processes 16 kHz mono audio in memory and keeps up to two seconds of recent samples for verification. It stores the count and combined speaker embedding under the signed-in user's Windows DPAPI protection in HKCU\Software\WakeDive. It saves no audio files. Mac and PC profiles stay separate. After activation, Skydive handles microphone and screen sharing.

**Coordinate on my network** is opt-in. Enable it on both devices on a trusted private LAN. The default active window is 30 minutes. The app checks elapsed time since mouse or keyboard input, without recording coordinates or keys. WDV1 UDP on port 47891 carries an identifier, activity time, audio level and status. A recent claim suppresses duplicate activations. Idle computers defer to active ones. Packets are unauthenticated and best effort, so lost packets can allow duplicate wakes. No firewall rules are added.

## Operating the tray

For a one-shot check, quit any running copy and launch `WakeDive.exe test-local`. The panel listens for up to 45 seconds or one detection, then releases the microphone and restores the selected action. This check never starts Skydive or saves a training sample. With three enrolled samples and Voice Match enabled it also checks the speaker.

- The app starts paused. Click **Pause listening** before changing devices or enrollment. The meter shows live input while listening. The listener waits when another app is recording or the desktop is locked.
- **Resume when the mic is free** enables automatic rearming. Otherwise a successful wake leaves Wake Dive paused. **Start paused at sign-in** adds a current-user Run entry.
- Voice mode uses a standard Windows administrator prompt to match Skydive on this PC. The elevated instance stays elevated until quit. Wake Dive checks the installed package, executable, foreground window and mic state before sending Ctrl+D once. Avoid changing focus during that handoff. Microphone ownership confirms capture only.
- The old Windows app has no Voice Match. Close it before training or testing.

## Build from source

Use Blood 0.0.21, Visual Studio Build Tools, and the Windows SDK on x64 Windows. Voice Match uses the Windows System32 ONNX Runtime API version 17 or later. The build fetches the pinned CAM++ weights and verifies their SHA-256. Both model files must stay beside WakeDive.exe.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\build\0.5.0\WakeDive-cli.exe probe
.\build\0.5.0\WakeDive-cli.exe speaker-check
```

The build checks native controls and tray callbacks, a loopback UDP probe, a synthetic numerical model input and Blood tests without recording. The CLI also supports detect, score FILE.pcm and compare A.pcm B.pcm for raw mono 16 kHz signed PCM16. Compare uses 0.3 to 2 second clips. It neither reads nor writes your enrolled profile.

The shared Blood package owns framing, FFT, MixedNet, detection, speaker features, cosine scoring and peer election. Windows owns the controls, capture, settings storage, ONNX API, Winsock and Skydive activation. The Swift menu bar uses Core Audio, Core ML and native macOS services. Apple speech double-checking, the optional energy gate, per-microphone enrollment groups and display-off handling are still Mac-specific.

The wake model is restricted to personal, non-commercial use. See MODEL_CARD.md, THIRD_PARTY.md and LICENSE.
