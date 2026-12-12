param([ValidateSet("cpu","cu118")][string]$TorchBuild="cu118")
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
