$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!$env:VCToolsInstallDir) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $env:Path += ';' + (Split-Path $vswhere)
        $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if (!$vs) { throw 'Install Visual Studio C++ Build Tools with the Windows SDK.' }
        # Import only the build environment for this PowerShell process.
        cmd.exe /d /c "call ""$vs\Common7\Tools\VsDevCmd.bat"" -arch=x64 -host_arch=x64 >nul && set" |
            ForEach-Object {
                if ($_ -match '^(PATH|INCLUDE|LIB|LIBPATH|VCToolsInstallDir|WindowsSdkDir|WindowsSDKVersion)=(.*)$') {
                    [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
                }
            }
    }
    $model = '../Models/hey_skydive.tflite'
    if ((Get-FileHash $model).Hash -ne '8785c43b84504db8444e8c79ad035d94fd16240daae692d21307ffeaaa463276') {
        throw 'Expected the original Hey Skydive model.'
    }
    $output = 'build/0.5.0'
    New-Item -ItemType Directory -Force $output | Out-Null
    $speaker = Join-Path $output 'campplus.onnx'
    $digest = '98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5'
    if (!(Test-Path -LiteralPath $speaker)) {
        $url = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx'
        curl.exe --fail --location --silent --show-error $url -o "$speaker.download"
        if ($LASTEXITCODE -or (Get-FileHash "$speaker.download").Hash -ne $digest) { throw 'CAM++ download failed verification.' }
        Move-Item -LiteralPath "$speaker.download" -Destination $speaker
    }
    if ((Get-FileHash $speaker).Hash -ne $digest) { throw 'Wrong CAM++ model.' }
    Set-Location ..
    blood check
    if ($LASTEXITCODE) { throw 'Blood check failed.' }
    blood lint
    if ($LASTEXITCODE) { throw 'Blood lint failed.' }
    blood test --release
    if ($LASTEXITCODE) { throw 'Blood tests failed.' }
    blood build wakedive.main --release -o windows/build/0.5.0/WakeDive-cli.exe
    Set-Location $PSScriptRoot
    if ($LASTEXITCODE) { throw 'Blood build failed.' }
    # Keep the console target for scripted tests. Use the same Blood entry point
    # with the Windows GUI subsystem for the app, including elevated launches.
    Copy-Item build/0.5.0/WakeDive-cli.exe build/0.5.0/WakeDive.exe -Force
    editbin.exe /nologo /subsystem:windows build/0.5.0/WakeDive.exe
    if ($LASTEXITCODE) { throw 'Could not select the Windows subsystem.' }
    mt.exe -nologo -manifest WakeDive.manifest '-outputresource:build/0.5.0/WakeDive.exe;#1'
    if ($LASTEXITCODE) { throw 'Could not enable native Windows controls.' }
    Copy-Item $model $output
    $check = Start-Process -FilePath "$output/WakeDive.exe" -ArgumentList 'ui-check' -WindowStyle Hidden -PassThru
    if (!$check.WaitForExit(10000) -or $check.ExitCode -ne 0) { throw "Tray or UDP check failed ($($check.ExitCode))." }
    & "$output/WakeDive-cli.exe" speaker-check
    if ($LASTEXITCODE) { throw 'Windows speaker model check failed.' }
    Copy-Item -LiteralPath '../LICENSE','../Models/MODEL_CARD.md','THIRD_PARTY.md','README.md' -Destination $output
    $bloodRoot = Split-Path (Split-Path (Get-Command blood.exe).Source)
    $notices = Join-Path $output 'Notices'
    New-Item -ItemType Directory -Path "$notices/Blood" -Force | Out-Null
    Copy-Item -LiteralPath "$bloodRoot/LICENSE","$bloodRoot/UNICODE-LICENSE.txt","$bloodRoot/THIRD-PARTY-NOTICES.md" -Destination "$notices/Blood"
    Copy-Item -LiteralPath '../Vendor/CMicroFrontend/LICENSE.pymicro-features' -Destination $notices
    $files = 'WakeDive.exe','campplus.onnx','hey_skydive.tflite','LICENSE','MODEL_CARD.md','THIRD_PARTY.md','README.md','Notices' |
        ForEach-Object { Join-Path $output $_ }
    Compress-Archive -LiteralPath $files -DestinationPath 'build/WakeDive-Blood-Windows-x64.zip' -Force
} finally {
    Pop-Location
}
