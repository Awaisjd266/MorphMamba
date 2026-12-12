param([ValidateRange(0.01,72)][double]$Hours=3)
. "$PSScriptRoot\common.ps1"
$statusPath = Join-Path $Root "reports\training\full_benchmark_status.json"
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    if ($state.status -eq "RUNNING") {
        $existing = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$state.supervisor_pid)
        if ($existing -and $existing.CommandLine -match "run_(three_hour_training|full_benchmark)\.py") {
            Write-Output ("A training supervisor is already running. PID=" + $state.supervisor_pid)
            Write-Output ("Deadline=" + $state.deadline_utc)
            return
        }
    }
}
New-Item -ItemType Directory -Force -Path (Join-Path $Root "reports\training"),(Join-Path $Root "logs\training") | Out-Null
$start = [DateTimeOffset]::UtcNow
$deadline = $start.AddHours($Hours)
$budget = [ordered]@{
    requested_start_utc = $start.ToString("o")
    deadline_utc = $deadline.ToString("o")
    duration_seconds = $Hours * 3600
    scope = "Full model, all three manifests, unchanged 150-epoch schedule; pause at wall-clock limit"
    status = "STARTING"
    output_root = $Root
}
$budget | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $Root "reports\training\three_hour_budget.json") -Encoding utf8
$watchdog = Start-Process -FilePath $Python -ArgumentList "-u","scripts/python/three_hour_watchdog.py" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput "logs/training/three_hour_watchdog.log" -RedirectStandardError "logs/training/three_hour_watchdog.err.log" -PassThru
$trainer = Start-Process -FilePath $Python -ArgumentList "-u","scripts/python/run_three_hour_training.py" -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput "logs/training/three_hour_run.log" -RedirectStandardError "logs/training/three_hour_run.err.log" -PassThru
Write-Output ("Training launcher PID=" + $trainer.Id + "; watchdog PID=" + $watchdog.Id)
Write-Output ("Stops at " + $deadline.ToLocalTime().ToString("yyyy-MM-dd HH:mm:ss zzz"))
Write-Output ("All data stays under " + $Root)
