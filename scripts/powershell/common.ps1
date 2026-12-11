$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location -LiteralPath $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$env:PIP_CACHE_DIR = Join-Path $Root "cache\pip"
$env:MPLCONFIGDIR = Join-Path $Root "cache\matplotlib"
$env:TORCH_HOME = Join-Path $Root "cache\torch"
$env:TEMP = Join-Path $Root "cache\temp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments, [string]$LogName="command")
    $log = Join-Path $Root ("logs\" + $LogName + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $log) | Out-Null
    & $Exe @Arguments 2>&1 | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    Add-Content -LiteralPath $log -Value ("EXIT_CODE=" + $code)
    if ($code -ne 0) { throw "Command failed with exit code $code. See $log" }
}
