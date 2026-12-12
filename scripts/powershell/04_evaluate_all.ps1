param([string]$Device="cpu", [switch]$CrossDomain)
. "$PSScriptRoot\common.ps1"
foreach ($source in @("CRACK500","DeepCrack537","CFD")) {
    foreach ($seed in @(42,123,2026)) {
        $checkpoint = "checkpoints/$source/full_seed$seed/best.pt"
        if (-not (Test-Path -LiteralPath $checkpoint)) { throw "No completed checkpoint: $checkpoint" }
        $targets = if ($CrossDomain) { @("CRACK500","DeepCrack537","CFD") } else { @($source) }
        foreach ($target in $targets) {
            $output = "results/metrics/$source-to-$target/seed$seed"
            Invoke-Checked $Python @("-m","morphmamba.cli","evaluate","--checkpoint",$checkpoint,"--manifest","data/manifests/$target.csv","--dataset",$target,"--device",$Device,"--output",$output) "inference\evaluation"
        }
    }
}
