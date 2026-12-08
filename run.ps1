param(
    [string]$Model = "",
    [switch]$Offline,
    [switch]$Cli,
    [switch]$Test,
    [int]$Port = 8000
)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "ERROR: Python 3.10+ was not found on PATH." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "data/orders.json") -or -not (Test-Path "data/policy.json")) {
    Write-Host "ERROR: Store data is missing. Run: python data/generate.py --me <your-email>" -ForegroundColor Red
    exit 1
}

function Get-OllamaModels {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($resp.StatusCode -eq 200) {
            return @((($resp.Content | ConvertFrom-Json).models | ForEach-Object { $_.name }))
        }
    } catch {}
    return $null
}

function Test-DockerReady {
    cmd /c "docker info >nul 2>&1"
    return ($LASTEXITCODE -eq 0)
}

if ($Offline) {
    Write-Host "==================================================" -ForegroundColor Yellow
    Write-Host "OFFLINE MODE: model not used" -ForegroundColor Yellow
    Write-Host "==================================================" -ForegroundColor Yellow
    $env:LLM_OFFLINE = "1"
    Remove-Item Env:\LLM_BASE_URL -ErrorAction SilentlyContinue
    Remove-Item Env:\LLM_MODEL -ErrorAction SilentlyContinue
    Remove-Item Env:\LLM_API_KEY -ErrorAction SilentlyContinue
} else {
    Remove-Item Env:\LLM_OFFLINE -ErrorAction SilentlyContinue
    $installed = Get-OllamaModels

    if ($null -eq $installed) {
        Write-Host "Ollama not reachable at 127.0.0.1:11434. Attempting to start Docker container 'hopfield-ollama'..." -ForegroundColor Cyan
        $dockerExe = "$env:LOCALAPPDATA\Programs\DockerDesktop\Docker Desktop.exe"
        $dockerReady = Test-DockerReady

        if (-not $dockerReady -and (Test-Path $dockerExe)) {
            Start-Process $dockerExe | Out-Null
            for ($i = 0; $i -lt 25; $i++) {
                if (Test-DockerReady) { $dockerReady = $true; break }
                Start-Sleep -Seconds 2
            }
        }

        if ($dockerReady) {
            cmd /c "docker start hopfield-ollama >nul 2>&1"
        }

        for ($i = 0; $i -lt 30; $i++) {
            $installed = Get-OllamaModels
            if ($null -ne $installed) { break }
            Start-Sleep -Seconds 2
        }
    }

    if ($null -eq $installed) {
        Write-Host "ERROR: Could not reach Ollama at http://127.0.0.1:11434 after starting 'hopfield-ollama' (60s timeout). Start Ollama or pass -Offline." -ForegroundColor Red
        exit 1
    }

    if ($Model) {
        $selectedModel = $Model
    } elseif ($env:LLM_MODEL) {
        $selectedModel = $env:LLM_MODEL
    } elseif ($installed -contains "qwen2.5:7b") {
        $selectedModel = "qwen2.5:7b"
    } elseif ($installed -contains "llama3.2:1b") {
        $selectedModel = "llama3.2:1b"
    } else {
        Write-Host "ERROR: Neither 'qwen2.5:7b' nor 'llama3.2:1b' is installed in local Ollama. Installed: $($installed -join ', '). Pass -Model <name> or pull a model." -ForegroundColor Red
        exit 1
    }

    if ($installed -notcontains $selectedModel) {
        Write-Host "ERROR: Requested model '$selectedModel' is not installed in Ollama. Installed: $($installed -join ', ')." -ForegroundColor Red
        exit 1
    }

    $env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
    $env:LLM_API_KEY = "ollama"
    $env:LLM_MODEL = $selectedModel

    $probeOk = $false
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        python -c "import llm; r = llm.chat([{'role': 'user', 'content': 'Say ok.'}], timeout=60); assert isinstance(r.get('content'), str) and r['content'].strip()"
        if ($LASTEXITCODE -eq 0) { $probeOk = $true; break }
        Start-Sleep -Seconds 2
    }
    if (-not $probeOk) {
        Write-Host "ERROR: Test call through llm.py failed for model '$selectedModel' at $($env:LLM_BASE_URL)." -ForegroundColor Red
        exit 1
    }
    Write-Host "Model ready: endpoint=$($env:LLM_BASE_URL) | model=$($env:LLM_MODEL) | status=reachable" -ForegroundColor Green
}

if ($Test) {
    $exitCode = 0
    Write-Host "`n--- Running pytest ---" -ForegroundColor Cyan
    python -m pytest -q
    if ($LASTEXITCODE -ne 0) { $exitCode = $LASTEXITCODE }
    Write-Host "`n--- Running injection fuzz suite ---" -ForegroundColor Cyan
    $env:PYTHONPATH = "."
    python tests/test_injection_fuzz.py
    if ($LASTEXITCODE -ne 0) { $exitCode = $LASTEXITCODE }
    Write-Host "`n--- Running eval/compare.py ---" -ForegroundColor Cyan
    python -u eval/compare.py
    if ($LASTEXITCODE -ne 0) { $exitCode = $LASTEXITCODE }
    exit $exitCode
}

if ($Cli) {
    python chat.py
    exit $LASTEXITCODE
}

$portBusy = $false
try {
    $tcp = [System.Net.Sockets.TcpClient]::new()
    $iar = $tcp.BeginConnect("127.0.0.1", $Port, $null, $null)
    if ($iar.AsyncWaitHandle.WaitOne(200, $false) -and $tcp.Connected) { $portBusy = $true }
    $tcp.Close()
} catch {}

if ($portBusy) {
    Write-Host "Web UI is already running at http://127.0.0.1:$Port - opening browser..." -ForegroundColor Green
    Start-Process "http://127.0.0.1:$Port"
    exit 0
}

Write-Host "Starting Web UI at http://127.0.0.1:$Port (press Ctrl+C to stop)..." -ForegroundColor Green
$env:PORT = "$Port"
Start-Process -FilePath "cmd.exe" -ArgumentList "/c timeout /t 2 >nul & start http://127.0.0.1:$Port" -WindowStyle Hidden | Out-Null

python -u app.py
