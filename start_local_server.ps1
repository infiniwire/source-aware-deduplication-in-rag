param(
    [string]$ModelPath = "$env:USERPROFILE/.cache/lm-studio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$serverPath = Join-Path $projectRoot '.tools/llama-b12681/llama-server.exe'
$logPath = Join-Path $projectRoot 'results/setup'

try {
    $health = Invoke-RestMethod -Uri 'http://127.0.0.1:1689/health' -TimeoutSec 3
    if ($health.status -eq 'ok') {
        Write-Output 'The local experiment server is ready on port 1689.'
        exit 0
    }
} catch {
    Write-Output 'Starting the local experiment server.'
}

if (!(Test-Path -LiteralPath $ModelPath)) {
    throw "Model file not found at $ModelPath"
}
if (!(Test-Path -LiteralPath $serverPath)) {
    $release = Invoke-RestMethod -Uri 'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12681'
    $asset = $release.assets | Where-Object { $_.name -match 'bin-win-vulkan-x64.zip$' } | Select-Object -First 1
    if (!$asset) { throw 'The selected Vulkan release is unavailable.' }
    $toolFolder = Join-Path $projectRoot '.tools'
    New-Item -ItemType Directory -Path $toolFolder -Force | Out-Null
    $archive = Join-Path $toolFolder 'llama-b12681.zip'
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $archive
    $hash = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLower()
    if ($asset.digest -and $asset.digest -ne "sha256:$hash") {
        throw 'The release checksum does not match.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath (Split-Path -Parent $serverPath) -Force
}

New-Item -ItemType Directory -Path $logPath -Force | Out-Null
$arguments = @(
    '-m', ('"' + $ModelPath + '"'),
    '--host', '127.0.0.1', '--port', '1689',
    '-ngl', '99', '-c', '32768', '-np', '4',
    '--jinja', '--chat-template-kwargs', '"{\"enable_thinking\":false}"'
)
$process = Start-Process -FilePath $serverPath -ArgumentList $arguments -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $logPath 'server.stdout.log') `
    -RedirectStandardError (Join-Path $logPath 'server.stderr.log')
$process.Id | Set-Content -LiteralPath (Join-Path $logPath 'server.pid')
Write-Output 'The model is loading. Wait for the health check before running the notebook.'
