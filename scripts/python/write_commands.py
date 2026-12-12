"""Regenerate portable Windows PowerShell entry points."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMON = r"""$ErrorActionPreference = "Stop"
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
    $null = Get-Command -Name $Exe -ErrorAction Stop
    $savedPreference = $ErrorActionPreference
    $code = -1
    try {
        # Windows PowerShell maps native stderr (including INFO logs) to ErrorRecords.
        # The native exit code decides success; logging errors remain terminating.
        $ErrorActionPreference = "Continue"
        & $Exe @Arguments 2>&1 | Tee-Object -FilePath $log -ErrorAction Stop
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $savedPreference }
    Add-Content -LiteralPath $log -Value ("EXIT_CODE=" + $code)
    if ($code -ne 0) { throw "Command failed with exit code $code. See $log" }
}
"""

SCRIPTS = {
    "00_setup": r"""param([ValidateSet("cpu","cu118")][string]$TorchBuild="cu118")
. "$PSScriptRoot\common.ps1"
if (-not (Test-Path -LiteralPath $Python)) {
    Invoke-Checked "py" @("-3.12","-m","venv",(Join-Path $Root ".venv")) "environment\venv"
}
Invoke-Checked $Python @("-m","pip","install","--upgrade","pip") "environment\pip"
Invoke-Checked $Python @("-m","pip","install","torch==2.7.1","--index-url",("https://download.pytorch.org/whl/"+$TorchBuild)) "environment\torch"
if ($TorchBuild -eq "cu118") {
    Invoke-Checked $Python @("-m","pip","install","--extra-index-url","https://download.pytorch.org/whl/cu118","-r","requirements-lock.txt") "environment\dependencies"
} else {
    Invoke-Checked $Python @("-m","pip","install","-r","requirements.txt") "environment\dependencies"
}
Invoke-Checked $Python @("-m","pip","install","--no-deps","-e",".") "environment\editable"
Invoke-Checked $Python @("-m","morphmamba.cli","environment") "environment\manifest"
""",
    "01_download_datasets": r"""param([string]$Dataset="all")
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
""",
    "02_verify": r"""param([string]$Device="cpu")
. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("-m","ruff","check","morphmamba","app","scripts/python","tests","run_app.py") "tests\lint"
Invoke-Checked $Python @("-m","mypy","morphmamba") "tests\types"
Invoke-Checked $Python @("-m","bandit","-c","pyproject.toml","-r","morphmamba","app","scripts/python","run_app.py","-ll") "tests\security"
Invoke-Checked $Python @("-m","pytest","-q","--junitxml=reports/verification/pytest.xml") "tests\pytest"
Invoke-Checked $Python @("-m","morphmamba.cli","verify","--device",$Device) "tests\full512"
""",
    "03_train_all": r"""param([string]$Device="cpu", [switch]$OverfitOnly)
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
""",
    "04_evaluate_all": r"""param([string]$Device="cpu", [switch]$CrossDomain)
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
""",
    "05_launch_app": r""". "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("run_app.py") "inference\app"
""",
    "06_git_release": r"""param([switch]$Push)
. "$PSScriptRoot\common.ps1"
Invoke-Checked "git" @("status","--short") "uploads\git_status"
$remote = & git remote get-url origin
if ($remote -ne "https://github.com/Awaisjd266/MorphMamba.git") { throw "Unexpected remote; push stopped" }
if ($Push) {
    $branch = & git branch --show-current
    if (-not $branch.StartsWith("codex/")) { throw "Use a dedicated codex/ branch" }
    Invoke-Checked "git" @("push","-u","origin",$branch) "uploads\git_push"
} else { Write-Output "Review tracked files, commit changes, then rerun with -Push." }
""",
    "07_zenodo_draft": r"""param([string]$Archive="release/archives/morphmamba-code-v0.1.0.zip")
. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("scripts/python/zenodo_draft.py","--archive",$Archive) "uploads\zenodo_draft"
""",
}

if __name__ == "__main__":
    directory = ROOT / "scripts/powershell"
    (directory / "common.ps1").write_text(COMMON, encoding="utf-8")
    for name, text in SCRIPTS.items():
        (directory / (name + ".ps1")).write_text(text, encoding="utf-8")
