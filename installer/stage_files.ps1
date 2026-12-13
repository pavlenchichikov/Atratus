param(
    [string]$RootDir = (Split-Path -Parent $PSScriptRoot),
    [switch]$SkipUvDownload
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RootDir = (Resolve-Path $RootDir).Path
$StageDir = Join-Path $RootDir "installer\stage"

if (Test-Path $StageDir) {
    Remove-Item -Path $StageDir -Recurse -Force
}
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

# Collect git-tracked files only so local DBs, models, secrets, and logs are excluded
$tracked = & git -C $RootDir -c core.quotepath=false ls-files
if ($LASTEXITCODE -ne 0) {
    throw "git ls-files failed in $RootDir"
}

$excludedPrefixes = @(".github/", "tests/", "installer/")
$excludedExact = @(
    ".gitignore",
    ".gitattributes",
    ".editorconfig",
    ".pre-commit-config.yaml",
    "Dockerfile",
    ".dockerignore",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "pyproject.toml",
    "setup_gpu.bat"
)

$copiedCount = 0
foreach ($rel in $tracked) {
    if ([string]::IsNullOrWhiteSpace($rel)) { continue }
    $norm = $rel.Replace("\", "/")

    $skip = $false
    foreach ($pref in $excludedPrefixes) {
        if ($norm.StartsWith($pref, [System.StringComparison]::OrdinalIgnoreCase)) {
            $skip = $true
            break
        }
    }
    if (-not $skip) {
        foreach ($ex in $excludedExact) {
            if ($norm.Equals($ex, [System.StringComparison]::OrdinalIgnoreCase)) {
                $skip = $true
                break
            }
        }
    }
    if (-not $skip -and $norm -match '^assets/screenshot-.*\.png$') {
        $skip = $true
    }
    if ($skip) { continue }

    $src = Join-Path $RootDir ($norm.Replace("/", "\"))
    if (-not (Test-Path $src -PathType Leaf)) { continue }

    $dst = Join-Path $StageDir ($norm.Replace("/", "\"))
    $dstParent = Split-Path -Parent $dst
    if (-not (Test-Path $dstParent)) {
        New-Item -ItemType Directory -Path $dstParent -Force | Out-Null
    }
    Copy-Item -Path $src -Destination $dst -Force
    $copiedCount++
}

# Copy built native Windows launchers
foreach ($exe in @("AtratusHub.exe", "AtratusCli.exe")) {
    $exePath = Join-Path $RootDir $exe
    if (-not (Test-Path $exePath -PathType Leaf)) {
        throw "Required launcher not found: $exePath (run launcher\build.bat first)"
    }
    Copy-Item -Path $exePath -Destination (Join-Path $StageDir $exe) -Force
}

# Copy bootstrap script into stage\installer
$stageInstallerDir = Join-Path $StageDir "installer"
if (-not (Test-Path $stageInstallerDir)) {
    New-Item -ItemType Directory -Path $stageInstallerDir -Force | Out-Null
}
$bootstrapSrc = Join-Path $RootDir "installer\bootstrap_env.ps1"
if (-not (Test-Path $bootstrapSrc -PathType Leaf)) {
    throw "Missing $bootstrapSrc"
}
Copy-Item -Path $bootstrapSrc -Destination (Join-Path $stageInstallerDir "bootstrap_env.ps1") -Force

# Download/bundle portable uv.exe unless -SkipUvDownload is set
if (-not $SkipUvDownload) {
    $toolsDir = Join-Path $RootDir "installer\tools"
    if (-not (Test-Path $toolsDir)) {
        New-Item -ItemType Directory -Path $toolsDir -Force | Out-Null
    }
    $cachedUv = Join-Path $toolsDir "uv.exe"
    if (-not (Test-Path $cachedUv -PathType Leaf)) {
        Write-Host "[Stage] Downloading portable uv.exe..." -ForegroundColor Yellow
        $zipPath = Join-Path $env:TEMP ("uv_stage_" + [guid]::NewGuid().ToString("N") + ".zip")
        $extractDir = Join-Path $env:TEMP ("uv_stage_ext_" + [guid]::NewGuid().ToString("N"))
        try {
            Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zipPath -UseBasicParsing
            Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
            $foundUv = Get-ChildItem -Path $extractDir -Filter "uv.exe" -Recurse | Select-Object -First 1
            if (-not $foundUv) {
                throw "uv.exe not found in downloaded archive."
            }
            Copy-Item -Path $foundUv.FullName -Destination $cachedUv -Force
        } finally {
            if (Test-Path $zipPath) { Remove-Item $zipPath -Force -ErrorAction SilentlyContinue }
            if (Test-Path $extractDir) { Remove-Item $extractDir -Recurse -Force -ErrorAction SilentlyContinue }
        }
    }
    Copy-Item -Path $cachedUv -Destination (Join-Path $stageInstallerDir "uv.exe") -Force
}

# Safety assertions
if (Test-Path (Join-Path $StageDir ".env")) {
    throw "SAFETY FAILURE: .env must not be staged!"
}
$badDbs = Get-ChildItem -Path $StageDir -Filter "*.db" -Recurse -ErrorAction SilentlyContinue
if ($badDbs) {
    throw "SAFETY FAILURE: .db files found in stage: $($badDbs.FullName -join ', ')"
}
foreach ($forbiddenDir in @("models", "tests", "backups", "logs", ".git")) {
    if (Test-Path (Join-Path $StageDir $forbiddenDir)) {
        throw "SAFETY FAILURE: forbidden directory '$forbiddenDir' found in stage!"
    }
}

Write-Host "[Stage] Staged $copiedCount tracked files + launchers + installer scripts into $StageDir" -ForegroundColor Green
