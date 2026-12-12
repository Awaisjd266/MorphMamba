. "$PSScriptRoot\common.ps1"
$statusPath = Join-Path $Root 'reports\training\model_comparison_status.json'
if (Test-Path -LiteralPath $statusPath) {
    $state = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    $process = Get-CimInstance Win32_Process -Filter ('ProcessId=' + [int]$state.supervisor_pid)
    if ($process -and $process.CommandLine -like '*run_model_comparisons.py*') {
        throw 'Comparison training is active. Preserve its checkpoints and stop that supervisor before changing its dependencies.'
    }
}
$cuda = & $Python -c "import torch; print(torch.version.cuda or 'cpu')"
$index = if ($cuda -eq '11.8') { 'https://download.pytorch.org/whl/cu118' } else { 'https://download.pytorch.org/whl/cpu' }
Invoke-Checked -Exe $Python -Arguments @('-m','pip','install','torchvision==0.22.1','--index-url',$index) -LogName 'environment/baseline_torchvision'
Invoke-Checked -Exe $Python -Arguments @('-m','pip','install','-e','.[comparisons]') -LogName 'environment/baseline_dependencies'
Invoke-Checked -Exe $Python -Arguments @('scripts/python/setup_baselines.py') -LogName 'environment/baseline_sources'
Invoke-Checked -Exe $Python -Arguments @('scripts/python/verify_baseline_devices.py') -LogName 'environment/baseline_devices'
