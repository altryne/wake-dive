# Run from Windows PowerShell. All audio is synthetic and stays in build/.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$app = Join-Path $PSScriptRoot 'build\0.5.0\WakeDive-cli.exe'
$clip = Join-Path $PSScriptRoot ("build\test-" + [guid]::NewGuid() + ".pcm")
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    [IO.File]::WriteAllBytes($clip, [byte[]]::new(64000))
    & $app score $clip
    if ($LASTEXITCODE -ne 1) { throw 'Silence must produce no wake.' }

    $voices = @($speaker.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'en-US'
    })
    if (!$voices.Count) { throw 'Install an English (US) Windows speech voice for these tests.' }
    foreach ($voice in $voices) {
        $speaker.SelectVoice($voice.VoiceInfo.Name)
        foreach ($phrase in 'Hey Skydive', 'Hey Sky Dive', 'Hey Sky Drive', 'Please turn on the lights') {
            $stream = New-Object IO.MemoryStream
            try {
                $speaker.SetOutputToAudioStream($stream, $format)
                $speaker.Speak($phrase)
                $speaker.SetOutputToNull()
                [IO.File]::WriteAllBytes($clip, [byte[]]::new(16000) + $stream.ToArray() + [byte[]]::new(32000))
            } finally {
                $stream.Dispose()
            }
            Write-Host "$($speaker.Voice.Name) / $phrase"
            & $app score $clip
            $result = $LASTEXITCODE
            if ($result -notin 0,1) { throw 'Blood scoring failed.' }
            if ($phrase -eq 'Hey Skydive' -and $result -ne 0) { throw 'Wake phrase missed.' }
            if ($phrase -eq 'Please turn on the lights' -and $result -ne 1) { throw 'Unrelated speech triggered.' }
            if ($phrase -eq 'Hey Sky Drive' -and $result -eq 0) { Write-Warning 'Sound-alike triggered.' }
        }
    }
} finally {
    $speaker.Dispose()
    if (Test-Path -LiteralPath $clip) { Remove-Item -LiteralPath $clip }
}
