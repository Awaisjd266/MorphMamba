. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("run_app.py") "inference\app"
