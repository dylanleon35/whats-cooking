# Project setup for Windows. Easiest: double-click setup.bat.
# Or, in PowerShell:  powershell -ExecutionPolicy Bypass -File setup.ps1
# Installs uv if needed, then the project's packages, then walks through the
# data, cleaning and checks (scripts/install.py). Safe to run again.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "== Installing uv and the project's packages =="
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $uvBin = Join-Path $HOME ".local\bin"
    if (-not (Test-Path (Join-Path $uvBin "uv.exe"))) {
        $answer = Read-Host "  ? uv (the tool that installs Python and the packages) isn't installed. Install it now? [Y/n]"
        if ($answer -match '^[nN]') {
            Write-Host "  See https://docs.astral.sh/uv/ to install it yourself, then run setup again."
            exit 1
        }
        powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    # The installer updates PATH for new windows only; use it in this one too.
    $env:Path = "$uvBin;$env:Path"
}
Write-Host "  [ok] $(uv --version)"

uv sync
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [!]  Installing the packages failed; see the messages above."
    exit $LASTEXITCODE
}

uv run python scripts/install.py @args
exit $LASTEXITCODE
