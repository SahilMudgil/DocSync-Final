# Deploying DocSync to Azure Container Apps

**Status: prepared, not executed.** Nothing below has been created on Azure yet. Run it only when the team
agrees, because it creates a billable (scale-to-zero) resource on the Azure for Students subscription.

DocSync reuses the infrastructure EvalGuard already runs on, so there is nothing new to provision except one app.

| Piece | Where |
|---|---|
| Image build | GitHub Actions, `.github/workflows/build-image.yml` (ACR Tasks are blocked on Azure for Students) |
| Image store | Azure Container Registry `deliveryfleetmasacr`, image `docsync` |
| Running app | Azure Container Apps, app `docsync`, environment `deliveryfleet-mas-env` (Malaysia West), resource group `deliveryfleet-rg` |
| LLM | Gemini (keys stored as Container App secrets). Ollama is not deployed: the cloud app has no GPU, so it uses Gemini only. |

## One-time setup (PowerShell, from the DocSync folder)

1. Push the repo to GitHub (or a fork) and give the build workflow registry credentials:

```powershell
$u = az acr credential show -n deliveryfleetmasacr --query username -o tsv
$p = az acr credential show -n deliveryfleetmasacr --query "passwords[0].value" -o tsv
gh secret set ACR_USERNAME --body $u
gh secret set ACR_PASSWORD --body $p
gh workflow run "Build image"; gh run watch
```

2. Create the app with the Gemini keys from `.env` as secrets (the script reads `.env` itself; keys are never echoed):

```powershell
./deploy/azure-deploy.ps1
```

3. Open the URL it prints (`https://docsync.<env-id>.malaysiawest.azurecontainerapps.io`).

## Update after a push to main

```powershell
./deploy/azure-deploy.ps1 -Update -Tag <commit sha>
```

## Stop between demos (no cost while stopped)

```powershell
az containerapp update -n docsync -g deliveryfleet-rg --min-replicas 0
```

The app scales to zero by default (`--min-replicas 0`); the first request after a pause takes ~20 s to start.

## Also enable the PR check on GitHub

Add repository secrets `GEMINI_API_KEY` (and optionally `GEMINI_API_KEY_2`, `_3`) so `docsync-pr.yml` runs in full mode.
Without them it runs in fast mode (rule engine). To make drift block merging, set repository variable
`DOCSYNC_STRICT=true`.
