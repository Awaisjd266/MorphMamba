. "$PSScriptRoot\common.ps1"
$statusPath = Join-Path $Root "reports\training\model_comparison_status.json"
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    $existing = Get-CimInstance Win32_Process -Filter ("ProcessId=" + [int]$state.supervisor_pid)
    if ($existing -and $existing.CommandLine -like '*run_model_comparisons.py*') {
        Write-Output ("Comparison supervisor already running. PID=" + $state.supervisor_pid)
        return
    }
}
$arguments = @('-u','scripts/python/run_model_comparisons.py')
$adopt = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -like ('*' + $Python + '*') -and
    $_.CommandLine -like '*morphmamba.cli*train*' -and $_.CommandLine -like '*checkpoints/CFD/full_seed42*' -and
    $_.CommandLine -like '*--stop-after-epoch 1*'
} | Select-Object -First 1
if ($adopt) { $arguments += @('--adopt-cpu-pid',[string]$adopt.ProcessId) }
New-Item -ItemType Directory -Force -Path (Join-Path $Root 'logs\training\comparisons') | Out-Null
$job = Start-Process -FilePath $Python -ArgumentList $arguments -WorkingDirectory $Root -WindowStyle Hidden -RedirectStandardOutput 'logs/training/comparisons/supervisor.log' -RedirectStandardError 'logs/training/comparisons/supervisor.err.log' -PassThru
Write-Output ("Comparison launcher PID=" + $job.Id)
Write-Output "Runs continue until all seed-42 comparisons finish; no three-hour deadline."
Write-Output ("Progress: " + $statusPath)
