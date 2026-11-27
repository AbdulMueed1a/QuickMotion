$ErrorActionPreference='Stop'
$taskDir=Join-Path $PSScriptRoot 'runtime/ffmpeg'
$taskProbe=Join-Path $taskDir 'bin/ffprobe.exe'
New-Item -ItemType Directory -Path $taskDir -Force | Out-Null
try { $taskLock=[System.IO.File]::Open((Join-Path $taskDir '.install.lock'),'OpenOrCreate','ReadWrite','None') }
catch { throw 'Another ffprobe installer is using this runtime; let it finish before retrying.' }
try {
if (-not (Get-Command ffprobe -ErrorAction SilentlyContinue) -and -not (Test-Path -LiteralPath $taskProbe)) {
    $taskSource=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'FFPROBE_SOURCE.json') -Raw | ConvertFrom-Json
    New-Item -ItemType Directory -Path $taskDir -Force | Out-Null
    $taskArchive=Join-Path $taskDir $taskSource.archive
    if (-not (Test-Path -LiteralPath $taskArchive)) {
        $taskAria=Join-Path $PSScriptRoot 'runtime/download_tool/aria2c.exe'
        if (Test-Path -LiteralPath $taskAria) {
            & $taskAria --continue=true --check-integrity=true --max-connection-per-server=8 --split=8 --min-split-size=1M --file-allocation=none --auto-file-renaming=false --allow-overwrite=false --max-tries=10 --retry-wait=10 --timeout=300 --console-log-level=error --summary-interval=60 --show-console-readout=false --enable-color=false "--dir=$taskDir" "--out=$($taskSource.archive).partial" "--checksum=sha-256=$($taskSource.sha256)" $taskSource.url
        } else {
            & curl.exe --fail --location --retry 5 --retry-all-errors --continue-at - --connect-timeout 60 --silent --show-error --output "$taskArchive.partial" $taskSource.url
        }
        if ($LASTEXITCODE -ne 0) { throw 'ffprobe archive download failed; partial preserved' }
        if ((Get-FileHash -LiteralPath "$taskArchive.partial" -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskSource.sha256) { throw 'ffprobe archive hash mismatch' }
        Move-Item -LiteralPath "$taskArchive.partial" -Destination $taskArchive
    }
    if ((Get-FileHash -LiteralPath $taskArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskSource.sha256) { throw 'Existing ffprobe archive hash mismatch' }
    $taskMembers=@(& tar.exe -tf $taskArchive)
    if ($LASTEXITCODE -ne 0) { throw 'Windows tar cannot read the verified 7z archive' }
    $taskSelected=@($taskMembers | Where-Object { $_ -match '^[^/]+/(bin/ffprobe\.exe|LICENSE|LICENSE\.txt|README\.txt)$' })
    if (@($taskSelected | Where-Object { $_ -like '*/bin/ffprobe.exe' }).Count -ne 1) { throw 'Unexpected ffprobe archive layout' }
    & tar.exe -xf $taskArchive -C $taskDir --strip-components=1 @taskSelected
    if ($LASTEXITCODE -ne 0) { throw 'ffprobe extraction failed' }
}
$taskExecutable=if (Test-Path -LiteralPath $taskProbe) { $taskProbe } else { (Get-Command ffprobe -ErrorAction Stop).Source }
$taskVersion=& $taskExecutable -version
if ($LASTEXITCODE -ne 0) { throw 'ffprobe executable check failed' }
$taskVersion | Select-Object -First 1
} finally { $taskLock.Dispose() }
