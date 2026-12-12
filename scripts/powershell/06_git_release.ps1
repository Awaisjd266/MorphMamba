param([switch]$Push)
. "$PSScriptRoot\common.ps1"
Invoke-Checked "git" @("status","--short") "uploads\git_status"
$remote = & git remote get-url origin
if ($remote -ne "https://github.com/Awaisjd266/MorphMamba.git") { throw "Unexpected remote; push stopped" }
if ($Push) {
    $branch = & git branch --show-current
    if (-not $branch.StartsWith("codex/")) { throw "Use a dedicated codex/ branch" }
    Invoke-Checked "git" @("push","-u","origin",$branch) "uploads\git_push"
} else { Write-Output "Review tracked files, commit changes, then rerun with -Push." }
