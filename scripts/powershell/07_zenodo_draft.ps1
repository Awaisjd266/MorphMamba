param([string]$Archive="release/archives/morphmamba-code-v0.1.0.zip")
. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("scripts/python/zenodo_draft.py","--archive",$Archive) "uploads\zenodo_draft"
