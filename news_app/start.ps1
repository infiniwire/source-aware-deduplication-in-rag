param([int]$Port = 8501)
$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Set up the news_app Python environment using the README first.'
}

$root = Split-Path -Parent $PSScriptRoot
if (-not $env:NEWS_LLM_BASE_URL) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root 'start_local_server.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'llama.cpp could not start.' }
    $deadline = (Get-Date).AddSeconds(60)
    $ready = $false
    do {
        try {
            $reply = Invoke-RestMethod 'http://127.0.0.1:1689/health' -TimeoutSec 2
            $ready = $reply.status -eq 'ok'
        } catch {
            Start-Sleep -Seconds 1
        }
    } until ($ready -or (Get-Date) -ge $deadline)
    if (-not $ready) { throw 'Local Qwen did not become ready within 60 seconds.' }
}

Push-Location $PSScriptRoot
try {
    & $python -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port --server.headless true
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
