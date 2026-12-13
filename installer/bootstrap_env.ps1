param(
    [string]$AppDir = (Split-Path -Parent $PSScriptRoot),
    [ValidateSet("cpu", "cuda")]
    [string]$Mode = "cpu",
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Invoke-Checked {
    param(
        [string]$Exe,
        [string[]]$ArgsList
    )
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE : $Exe $($ArgsList -join ' ')"
    }
}

try {
    $AppDir = (Resolve-Path $AppDir).Path
    Write-Host "======================================================" -ForegroundColor Cyan
    Write-Host " Atratus Python Environment Bootstrap ($Mode)" -ForegroundColor Cyan
    Write-Host " Target: $AppDir" -ForegroundColor Cyan
    Write-Host "======================================================" -ForegroundColor Cyan

    # 1. Seed missing user config files from templates without overwriting existing ones
    $templates = @(
        @(".env.example", ".env"),
        @("auto_trader_config.example.json", "auto_trader_config.json"),
        @("scheduler_config.example.json", "scheduler_config.json"),
        @("macro_calendar.example.json", "macro_calendar.json"),
        @("watchlist.example.json", "watchlist.json")
    )
    foreach ($pair in $templates) {
        $src = Join-Path $AppDir $pair[0]
        $dst = Join-Path $AppDir $pair[1]
        if ((Test-Path $src) -and -not (Test-Path $dst)) {
            Copy-Item -Path $src -Destination $dst -Force
            Write-Host "[Config] Created $($pair[1]) from $($pair[0])"
        }
    }

    # 2. Locate or download uv.exe
    $installerDir = Join-Path $AppDir "installer"
    if (-not (Test-Path $installerDir)) {
        New-Item -ItemType Directory -Path $installerDir -Force | Out-Null
    }
    $localUv = Join-Path $installerDir "uv.exe"
    $uvExe = $null

    if (Test-Path $localUv) {
        $uvExe = $localUv
    } else {
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
        if ($uvCmd) {
            $uvExe = $uvCmd.Source
        }
    }

    if (-not $uvExe) {
        Write-Host "[1/4] Downloading uv package manager..." -ForegroundColor Yellow
        $zipPath = Join-Path $env:TEMP ("uv_" + [guid]::NewGuid().ToString("N") + ".zip")
        $extractDir = Join-Path $env:TEMP ("uv_ext_" + [guid]::NewGuid().ToString("N"))
        try {
            Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zipPath -UseBasicParsing
            Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
            $foundUv = Get-ChildItem -Path $extractDir -Filter "uv.exe" -Recurse | Select-Object -First 1
            if (-not $foundUv) {
                throw "uv.exe not found inside downloaded archive."
            }
            Copy-Item -Path $foundUv.FullName -Destination $localUv -Force
            $uvExe = $localUv
        } finally {
            if (Test-Path $zipPath) { Remove-Item $zipPath -Force -ErrorAction SilentlyContinue }
            if (Test-Path $extractDir) { Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue }
        }
    }
    Write-Host "[uv] Using $uvExe"

    # 3. Install isolated Python 3.12 and create .venv inside AppDir
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $AppDir ".python"
    $env:UV_CACHE_DIR = Join-Path $AppDir ".uv-cache"

    Write-Host "[2/4] Installing isolated Python 3.12..." -ForegroundColor Yellow
    Invoke-Checked -Exe $uvExe -ArgsList @("python", "install", "3.12")

    $venvDir = Join-Path $AppDir ".venv"
    Write-Host "[3/4] Creating virtual environment at $venvDir..." -ForegroundColor Yellow
    Invoke-Checked -Exe $uvExe -ArgsList @("venv", "--python", "3.12", "--seed", "--allow-existing", $venvDir)

    $venvPy = Join-Path $venvDir "Scripts\python.exe"
    if (-not (Test-Path $venvPy)) {
        throw "Virtual environment Python not found at $venvPy"
    }

    # 4. Install dependencies
    $reqPath = Join-Path $AppDir "requirements.txt"
    if (-not (Test-Path $reqPath)) {
        throw "requirements.txt not found at $reqPath"
    }

    Write-Host "[4/4] Installing Python dependencies ($Mode mode)..." -ForegroundColor Yellow
    if ($Mode -eq "cpu") {
        Invoke-Checked -Exe $uvExe -ArgsList @(
            "pip", "install", "--python", $venvPy,
            "torch>=2.5,<3", "--index-url", "https://download.pytorch.org/whl/cpu"
        )

        $tmpReq = Join-Path $env:TEMP ("atratus_cpu_req_" + [guid]::NewGuid().ToString("N") + ".txt")
        try {
            $filteredLines = Get-Content -Path $reqPath -Encoding UTF8 | Where-Object {
                $t = $_.Trim()
                (-not $t.StartsWith("--extra-index-url")) -and ($t -notmatch '^\s*torch\b')
            }
            [System.IO.File]::WriteAllLines($tmpReq, $filteredLines, (New-Object System.Text.UTF8Encoding($false)))
            Invoke-Checked -Exe $uvExe -ArgsList @("pip", "install", "--python", $venvPy, "-r", $tmpReq)
        } finally {
            if (Test-Path $tmpReq) { Remove-Item $tmpReq -Force -ErrorAction SilentlyContinue }
        }
    } else {
        Invoke-Checked -Exe $uvExe -ArgsList @(
            "pip", "install", "--python", $venvPy,
            "--index-strategy", "unsafe-best-match",
            "-r", $reqPath
        )
    }

    # 5. Smoke verification
    Write-Host "[Verify] Checking core imports..." -ForegroundColor Yellow
    Invoke-Checked -Exe $venvPy -ArgsList @(
        "-c",
        "import fastapi, uvicorn, lightgbm, catboost, torch, pandas; print('Environment ready | PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
    )

    # 6. Clean uv cache to save disk space
    $cacheDir = Join-Path $AppDir ".uv-cache"
    if (Test-Path $cacheDir) {
        Remove-Item -Path $cacheDir -Recurse -Force -ErrorAction SilentlyContinue
    }

    Write-Host ""
    Write-Host "Setup completed successfully!" -ForegroundColor Green
    exit 0
} catch {
    Write-Host ""
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    if (-not $NonInteractive -and -not [Console]::IsInputRedirected) {
        Read-Host "Press Enter to exit"
    }
    exit 1
}
