# Remove everything deploy.ps1 created (bucket contents and images included). Asks Terraform to show the plan first.
param([string]$Region = "us-east-2")
$ErrorActionPreference = "Stop"
$tfDir = Join-Path (Split-Path -Parent $PSScriptRoot) "deploy\terraform"
Push-Location $tfDir
try {
    terraform destroy -input=true "-var=region=$Region"
    if ($LASTEXITCODE -ne 0) { throw "terraform destroy failed" }
} finally { Pop-Location }
