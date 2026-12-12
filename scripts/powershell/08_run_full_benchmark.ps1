param([ValidateSet("cpu","cuda")][string]$Device="cpu")
. "$PSScriptRoot\common.ps1"
$statusPath = Join-Path $Root "reports\training\full_benchmark_status.json"
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    if ($state.status -eq "RUNNING") {
        $existing = Get-Process -Id $state.supervisor_pid -ErrorAction SilentlyContinue
        if ($null -ne $existing) {
            Write-Output ("Full benchmark already running. Supervisor PID=" + $state.supervisor_pid)
            Write-Output ("Progress: " + $statusPath)
            return
        }
    }
}
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$stdout = Join-Path $Root ("logs\training\full_benchmark_" + $stamp + ".log")
$stderr = Join-Path $Root ("logs\training\full_benchmark_" + $stamp + "_errors.log")
$process = Start-Process -FilePath $Python -ArgumentList @("-u","scripts/python/run_full_benchmark.py","--device",$Device) -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
Write-Output ("Full benchmark launcher PID=" + $process.Id)
Write-Output ("Progress: " + $statusPath)
Write-Output ("Log: " + $stdout)
