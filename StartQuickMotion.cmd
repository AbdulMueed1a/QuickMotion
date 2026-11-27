@echo off
cd /d "%~dp0"
if not exist "%SystemRoot%\System32\msvcp140.dll" (
  if not exist "runtime\prerequisites\vc_redist.x64.exe" (
    echo The Microsoft Windows runtime is missing. Extract the complete portable folder.
    pause
    exit /b 1
  )
  "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "$s = Get-AuthenticodeSignature -LiteralPath 'runtime/prerequisites/vc_redist.x64.exe'; if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notlike '*Microsoft Corporation*') { exit 1 }"
  if errorlevel 1 (
    echo The Microsoft runtime installer could not be verified. Recopy the complete portable folder.
    pause
    exit /b 1
  )
  echo Installing the Microsoft Windows runtime. Windows may ask for administrator approval.
  start /wait "" "runtime\prerequisites\vc_redist.x64.exe" /install /passive /norestart
  if not exist "%SystemRoot%\System32\msvcp140.dll" (
    echo Runtime installation did not finish. Restart Windows if requested, then try again.
    pause
    exit /b 1
  )
)
if not exist "app\node_modules\electron\dist\electron.exe" (
  echo QuickMotion desktop dependencies are missing. Run .\setup.ps1 and run "npm install" inside app\, then try again.
  pause
  exit /b 1
)
if not exist "runtime\python\python.exe" if not exist ".venv\Scripts\python.exe" (
  echo QuickMotion Python environment is missing. Run .\setup.ps1 first, then try again.
  pause
  exit /b 1
)
start "" "app\node_modules\electron\dist\electron.exe" "app"
