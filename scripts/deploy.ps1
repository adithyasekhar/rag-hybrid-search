# Deploy the RAG API to AWS: ECR + S3 index + Lambda + API Gateway (deploy/terraform).
#
#   aws login                                    # or any AWS credentials; check with: aws sts get-caller-identity
#   .\scripts\deploy.ps1 -IndexDir index-contextual -DatabricksHost https://<workspace>.cloud.databricks.com
#
# Steps: (1) create the registry, bucket and secret only; (2) build and push the image tagged with the git SHA;
# (3) upload the index; (4) store the Databricks token in Secrets Manager (typed at a hidden prompt; kept out of
# shell history, process arguments and Terraform state) when the embedder is Databricks; (5) create the function and API. Re-running is safe.
param(
    [string]$IndexDir = "index-contextual",
    [string]$IndexPrefix = "handbook/contextual-v1",
    [string]$Region = "us-east-2",
    [string]$Embedder = "databricks:databricks-gte-large-en",
    [string]$DatabricksHost = "",
    [string]$AlertEmail = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$tfDir = Join-Path $root "deploy\terraform"
if (-not (Get-Command terraform -ErrorAction SilentlyContinue)) {
    $wg = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Hashicorp.Terraform*\terraform.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $wg) { throw "terraform not found: install it (winget install Hashicorp.Terraform)" }
    Set-Alias terraform $wg.FullName -Scope Script
}

function Invoke-Checked([string]$what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

if (-not (Test-Path (Join-Path $root "$IndexDir\manifest.json"))) { throw "No index at $IndexDir (build it first)" }
$sha = (git -C $root rev-parse --short=12 HEAD).Trim()
if (git -C $root status --porcelain) { $sha = "$sha-dirty-$(Get-Date -Format yyyyMMddHHmmss)" }

$tfVars = @("-var=region=$Region", "-var=index_prefix=$IndexPrefix", "-var=embedder=$Embedder",
            "-var=databricks_host=$DatabricksHost", "-var=alert_email=$AlertEmail", "-var=image_tag=$sha")

Push-Location $tfDir
try {
    Invoke-Checked "terraform init" { terraform init -input=false }
    Write-Host "== 1/5 registry, bucket, secret"
    Invoke-Checked "terraform apply (base)" { terraform apply -input=false -auto-approve @tfVars "-var=create_function=false" }
    $repo = (terraform output -raw ecr_repository_url)
    $indexUri = (terraform output -raw index_s3_uri)
    $secretArn = (terraform output -raw databricks_token_secret_arn 2>$null)
} finally { Pop-Location }

Write-Host "== 2/5 image $repo`:$sha"
$registry = $repo.Split("/")[0]
Invoke-Checked "ecr login" { aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $registry }
Invoke-Checked "docker build" { docker build --provenance=false -t "$repo`:$sha" $root }
Invoke-Checked "docker push" { docker push "$repo`:$sha" }

Write-Host "== 3/5 index -> $indexUri"
Invoke-Checked "index upload" { aws s3 sync (Join-Path $root $IndexDir) $indexUri --delete --exclude "query_cache.sqlite*" --exclude "*.lock" }

if ($secretArn -and $Embedder.StartsWith("databricks")) {
    $has = aws secretsmanager list-secret-version-ids --secret-id $secretArn --query "length(Versions)" --output text
    if ($has -eq "0") {
        Write-Host "== 4/5 Databricks token (used only to embed queries; use a token scoped to model serving)"
        $secure = Read-Host -AsSecureString "Databricks token"
        $plain = [System.Net.NetworkCredential]::new("", $secure).Password
        $tmp = New-TemporaryFile
        try {
            Set-Content -Path $tmp -Value $plain -NoNewline -Encoding ascii
            Invoke-Checked "put secret" { aws secretsmanager put-secret-value --secret-id $secretArn --secret-string "file://$tmp" | Out-Null }
        } finally { Remove-Item $tmp -Force; $plain = $null }
    } else { Write-Host "== 4/5 Databricks token already stored" }
}

Write-Host "== 5/5 function + API"
Push-Location $tfDir
try {
    Invoke-Checked "terraform apply" { terraform apply -input=false -auto-approve @tfVars }
    $url = terraform output -raw api_url
} finally { Pop-Location }
Write-Host "`nAPI: $url"
Write-Host "Key: terraform -chdir=deploy/terraform output -raw api_key"
Write-Host "Try: curl.exe -s -X POST ${url}search -H `"x-api-key: <key>`" -H `"content-type: application/json`" -d '{`"query`": `"lost laptop`"}'"
