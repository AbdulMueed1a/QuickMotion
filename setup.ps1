param([ValidateSet('cpu','cu126')] [string]$TorchBackend='cpu')
$ErrorActionPreference='Stop'
$env:UV_HTTP_TIMEOUT='300'
$env:UV_CONCURRENT_DOWNLOADS='2'
Set-Location -LiteralPath $PSScriptRoot
& ./install_ffprobe.ps1
$revision='e3876097a9c4d9c1758d058d9e70c64f0cdba4c4'
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ first.' }
# Build safe.directory override for git - needed when folder is owned by another user (e.g. copied from another machine)
$upstreamResolved=(Resolve-Path -LiteralPath 'runtime/upstream' -ErrorAction SilentlyContinue)
$upstreamPath=if ($upstreamResolved) { $upstreamResolved.Path } else { Join-Path $PSScriptRoot 'runtime/upstream' }
$safeDir="safe.directory=$($upstreamPath -replace '\\','/')"
if (-not (Test-Path -LiteralPath 'runtime/upstream/.git')) {
    git clone https://github.com/ryanrudes/gvhmr.git runtime/upstream
    if ($LASTEXITCODE -ne 0) { throw 'GVHMR clone failed' }
    git '-c' $safeDir -C runtime/upstream checkout --detach $revision
    if ($LASTEXITCODE -ne 0) { throw 'Pinned revision checkout failed' }
}
$actual=git '-c' $safeDir -C runtime/upstream rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw "git rev-parse failed (exit $LASTEXITCODE). Directory ownership mismatch -- run once: git config --global --add $safeDir" }
if ($actual.Trim() -ne $revision) { throw 'Existing GVHMR checkout differs from the pinned revision; preserve it and inspect before continuing.' }
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    uv venv .venv --python 3.12.12 --seed
    if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
}
uv pip install --python .venv/Scripts/python.exe setuptools==80.9.0 wheel==0.45.1
if ($LASTEXITCODE -ne 0) { throw 'Build dependencies failed' }
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url "https://download.pytorch.org/whl/$TorchBackend"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
uv pip install --python .venv/Scripts/python.exe chumpy==0.70 --no-build-isolation
if ($LASTEXITCODE -ne 0) { throw 'Legacy body model dependency failed' }
uv pip install --python .venv/Scripts/python.exe -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw 'GVHMR dependencies failed' }
uv pip install --python .venv/Scripts/python.exe --no-deps --editable runtime/upstream
if ($LASTEXITCODE -ne 0) { throw 'Pinned GVHMR source registration failed' }
uv pip freeze --python .venv/Scripts/python.exe | Set-Content -LiteralPath runtime/installed_requirements.txt -Encoding UTF8
if (-not (Test-Path -LiteralPath 'app/node_modules/electron/dist/electron.exe')) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host 'Installing Electron desktop dependencies in app/...'
        npm --prefix app install
        if ($LASTEXITCODE -ne 0) { throw 'Electron UI dependency installation failed' }
    } else {
        Write-Host 'Node.js/npm not found. Install Node.js LTS and run: cd app && npm install'
    }
}
& .venv/Scripts/python.exe run.py --preflight
if ($LASTEXITCODE -eq 2) { Write-Host 'Preflight lists remaining dependencies and model assets; no weights were downloaded.' }
elseif ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
