param([string]$Device="cpu")
. "$PSScriptRoot\common.ps1"
Invoke-Checked $Python @("-m","ruff","check","morphmamba","app","scripts/python","tests","run_app.py") "tests\lint"
Invoke-Checked $Python @("-m","mypy","morphmamba") "tests\types"
Invoke-Checked $Python @("-m","bandit","-c","pyproject.toml","-r","morphmamba","app","scripts/python","run_app.py","-ll") "tests\security"
Invoke-Checked $Python @("-m","pytest","-q","--junitxml=reports/verification/pytest.xml") "tests\pytest"
Invoke-Checked $Python @("-m","morphmamba.cli","verify","--device",$Device) "tests\full512"
