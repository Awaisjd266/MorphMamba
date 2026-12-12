param([string]$Dataset="all")
. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("-m","morphmamba.datasets.acquire","--dataset",$Dataset) "datasets\download"
$datasets = if ($Dataset -eq "all") { @("CRACK500","DeepCrack537","CFD") } else { @($Dataset) }
foreach ($item in $datasets) {
    $manifest = "data/manifests/$item.csv"
    if (Test-Path -LiteralPath $manifest) {
        Invoke-Checked $Python @("-m","morphmamba.cli","audit","--manifest",$manifest) "datasets\audit"
    } else {
        Invoke-Checked $Python @("-m","morphmamba.datasets.prepare","--dataset",$item) "datasets\prepare"
    }
}
