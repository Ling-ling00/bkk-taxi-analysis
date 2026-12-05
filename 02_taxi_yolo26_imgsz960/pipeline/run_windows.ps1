# One-click setup + train/evaluate/predict on Windows with an NVIDIA GPU.
# Safe to run again: it reuses .venv, skips installs that are already done, and
# resumes training if a previous run was interrupted.
param([string]$Config = "config.yaml")
$ErrorActionPreference = "Continue"   # native tools (pip, ultralytics) write progress to stderr
Set-Location -Path $PSScriptRoot
$logDir = Join-Path (Split-Path $PSScriptRoot -Parent) "outputs\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$cfgName = [IO.Path]::GetFileNameWithoutExtension($Config)
$log = Join-Path $logDir "windows_run_$cfgName.log"
function Say($m) { $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $m; Write-Host $line -ForegroundColor Cyan; Add-Content -Path $log -Value $line -Encoding utf8 }
function Run($exe, [string[]]$argv) {
    & $exe @argv 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8 }
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $exe $($argv -join ' ')" }
}
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
Say "==== start $(Get-Date) config=$Config"

try {
    # 1. GPU
    $smi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
    if (-not $smi) { throw "nvidia-smi not found: NVIDIA driver missing, cannot train on GPU" }
    $smiOut = (& nvidia-smi) -join "`n"
    Add-Content -Path $log -Value $smiOut -Encoding utf8
    $cuda = [regex]::Match($smiOut, "CUDA (?:UMD |Driver )?Version:\s*([0-9]+)\.([0-9]+)")
    if (-not $cuda.Success) { throw "could not read the CUDA version from nvidia-smi (see log)" }
    $cv = if ($cuda.Success) { [int]$cuda.Groups[1].Value * 10 + [int]$cuda.Groups[2].Value } else { 0 }
    $tag = if ($cv -ge 130) { "cu130" } elseif ($cv -ge 128) { "cu128" } elseif ($cv -ge 126) { "cu126" } elseif ($cv -ge 124) { "cu124" } elseif ($cv -ge 121) { "cu121" } else { "cu118" }
    Say "GPU driver CUDA $($cuda.Value) -> PyTorch wheels $tag"

    # 2. Python
    $py = $null
    foreach ($v in @("3.12", "3.11", "3.13", "3.14", "3.10")) {
        try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break } } catch {}
    }
    if (-not $py -and (Get-Command python -ErrorAction SilentlyContinue)) { $py = @("python") }
    if (-not $py) { throw "Python 3.10-3.14 not found. Install it from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and run this again." }
    $venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPy)) {
        Say "creating .venv with $($py -join ' ')"
        if ($py.Count -gt 1) { Run $py[0] @($py[1], "-m", "venv", ".venv") } else { Run $py[0] @("-m", "venv", ".venv") }
    }
    Run $venvPy @("--version")

    # 3. Packages
    & $venvPy -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say "installing PyTorch ($tag) - large download, can take a while"
        Run $venvPy @("-m", "pip", "install", "--upgrade", "pip")
        Run $venvPy @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/$tag")
    }
    Say "installing requirements"
    Run $venvPy @("-m", "pip", "install", "-r", "requirements.txt")   # keeps an already-installed opencv (no --upgrade)
    # Windows Smart App Control / WDAC can block DLLs of brand-new wheels ("An Application Control
    # policy has blocked this file"). If only cv2 is blocked, fall back to older, widely used
    # OpenCV builds instead of touching Windows security settings.
    & $venvPy check_env.py 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8 }
    $code = $LASTEXITCODE
    foreach ($cvver in @("4.11.0.86", "4.10.0.84", "4.9.0.80")) {
        if ($code -ne 2) { break }
        Say "cv2 blocked by Windows - trying opencv-python==$cvver"
        Run $venvPy @("-m", "pip", "uninstall", "-y", "opencv-python", "opencv-python-headless")
        Run $venvPy @("-m", "pip", "install", "opencv-python==$cvver")
        & $venvPy check_env.py 2>&1 | ForEach-Object { $l = "$_"; Write-Host $l; Add-Content -Path $log -Value $l -Encoding utf8 }
        $code = $LASTEXITCODE
    }
    if ($code -ne 0) { throw "environment check failed (see FAIL lines above)" }

    # 4. Pipeline: run_all.py --auto decides where to start (prepare / train / resume / evaluate)
    Say "running: python run_all.py --config $Config --auto"
    Run $venvPy @("run_all.py", "--config", $Config, "--auto")
    Say "==== ALL DONE"
} catch {
    Say "==== FAILED: $_"
}
