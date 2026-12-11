param([string]$Device="cpu", [switch]$OverfitOnly)
. "$PSScriptRoot\common.ps1"
foreach ($dataset in @("CRACK500","DeepCrack537","CFD")) {
    $seeds = if ($OverfitOnly) { @(42) } else { @(42,123,2026) }
    foreach ($seed in $seeds) {
        $name = if ($OverfitOnly) { "overfit_full_seed$seed" } else { "full_seed$seed" }
        $output = "checkpoints/$dataset/$name"
        $arguments = @("-u","-m","morphmamba.cli","train","--dataset",$dataset,"--manifest","data/manifests/$dataset.csv","--seed","$seed","--device",$Device,"--output",$output)
        if ($OverfitOnly) { $arguments += @("--overfit","--epochs","120") }
        if (Test-Path -LiteralPath "$output/latest.pt") { $arguments += @("--resume","$output/latest.pt") }
        Invoke-Checked $Python $arguments "training\$dataset"
    }
}
