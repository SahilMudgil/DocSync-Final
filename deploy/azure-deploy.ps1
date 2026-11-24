<#
.SYNOPSIS
  Create or update the DocSync Azure Container App (see deploy/DEPLOY.md). Not run automatically.
.DESCRIPTION
  Reads GEMINI_API_KEY* from .env and stores them as Container App secrets (values are never printed).
  Uses the existing registry deliveryfleetmasacr and environment deliveryfleet-mas-env.
.EXAMPLE
  ./deploy/azure-deploy.ps1                 # create
  ./deploy/azure-deploy.ps1 -Update -Tag abc1234
#>
param(
    [switch]$Update,
    [string]$Tag = "latest",
    [string]$Name = "docsync",
    [string]$ResourceGroup = "deliveryfleet-rg",
    [string]$Environment = "deliveryfleet-mas-env",
    [string]$Registry = "deliveryfleetmasacr"
)
$ErrorActionPreference = "Stop"
$image = "$Registry.azurecr.io/docsync:$Tag"

if ($Update) {
    az containerapp update --name $Name --resource-group $ResourceGroup --image $image | Out-Null
    Write-Host "Updated $Name to $image"
    exit 0
}

$envFile = Join-Path $PSScriptRoot "..\.env"
if (-not (Test-Path $envFile)) { throw ".env not found; it must contain GEMINI_API_KEY" }
$secrets = @(); $envVars = @()
$i = 0
Get-Content $envFile | Where-Object { $_ -match '^(GEMINI_API_KEY(_\d+)?)=(.+)$' } | ForEach-Object {
    $i++
    $secretName = "gemini-key-$i"
    $secrets += "$secretName=$($Matches[3].Trim())"
    $envVars += "$($Matches[1])=secretref:$secretName"
}
if ($i -eq 0) { throw "No GEMINI_API_KEY entries in .env" }

$u = az acr credential show -n $Registry --query username -o tsv
$p = az acr credential show -n $Registry --query "passwords[0].value" -o tsv
az containerapp create --name $Name --resource-group $ResourceGroup --environment $Environment `
    --image $image --registry-server "$Registry.azurecr.io" --registry-username $u --registry-password $p `
    --ingress external --target-port 8501 --cpu 1.0 --memory 2.0Gi --min-replicas 0 --max-replicas 1 `
    --secrets $secrets --env-vars ($envVars + "DOCSYNC_PROVIDER=gemini") | Out-Null
$fqdn = az containerapp show -n $Name -g $ResourceGroup --query properties.configuration.ingress.fqdn -o tsv
Write-Host "DocSync is deployed with $i Gemini key(s): https://$fqdn"
