<#
.SYNOPSIS
  Start DocSync locally: the portable Ollama server (GPU) and the Streamlit dashboard.
.DESCRIPTION
  Ollama is the portable build in ..\ollama (models stored in ..\ollama\models), so nothing is installed
  system-wide. Gemini keys are read from .env by DocSync itself.
.EXAMPLE
  ./start.ps1                 # Ollama + dashboard on http://localhost:8501
  ./start.ps1 -NoOllama       # dashboard only (Gemini / fast mode)
  ./start.ps1 -Demo           # run the before/after demo in the terminal instead of the dashboard
#>
param(
    [switch]$NoOllama,
    [switch]$Demo,
    [int]$Port = 8501
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "venv not found. Create it first:" -ForegroundColor Yellow
    Write-Host "  uv venv venv --python 3.12; `$env:VIRTUAL_ENV='venv'; uv pip install -r requirements.txt -r requirements-ml.txt -e ."
    exit 2
}

if (-not $NoOllama) {
    $ollamaDir = Resolve-Path (Join-Path $root "..\ollama") -ErrorAction SilentlyContinue
    $ollamaExe = if ($ollamaDir) { Join-Path $ollamaDir "ollama.exe" } else { $null }
    $running = $false
    try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 2 | Out-Null; $running = $true } catch {}
    if ($running) {
        Write-Host "[ok] Ollama already running on :11434" -ForegroundColor Green
    } elseif ($ollamaExe -and (Test-Path $ollamaExe)) {
        $env:OLLAMA_MODELS = Join-Path $ollamaDir "models"
        $env:OLLAMA_HOST = "127.0.0.1:11434"
        Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $ollamaDir "serve.log") -RedirectStandardError (Join-Path $ollamaDir "serve.err.log")
        foreach ($i in 1..20) {
            try { Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 1 | Out-Null; $running = $true; break } catch { Start-Sleep -Milliseconds 500 }
        }
        Write-Host ($(if ($running) { "[ok] Started portable Ollama ($ollamaExe)" } else { "[!!] Ollama did not start; see ollama\serve.err.log" }))
    } else {
        Write-Host "[--] Ollama not found in ..\ollama; continuing with Gemini / fast mode." -ForegroundColor Yellow
    }
}

& $python -m docsync.cli doctor
if ($Demo) {
    & $python -m docsync.cli demo
    exit $LASTEXITCODE
}
Write-Host "Dashboard: http://localhost:$Port" -ForegroundColor Cyan
& $python -m streamlit run (Join-Path $root "dashboard\streamlit_app.py") --server.port $Port
