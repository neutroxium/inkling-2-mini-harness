<#
.SYNOPSIS
  Start llama-server on the untouched Inkling-2-Mini base weights (no LoRA by default).
.EXAMPLE
  .\scripts\start_server.ps1 -Model D:\models\Inkling-2-Mini-IQ4_NL.gguf
.EXAMPLE
  .\scripts\start_server.ps1 -GpuLayers 0 -ExtraArgs "--no-repack"
#>
param(
    [string]$Model = $env:INKLING_MODEL,
    [string]$ServerExe = $env:LLAMA_SERVER,
    [int]$Port = 8089,
    [int]$Ctx = 16384,
    [int]$Parallel = 2,
    [int]$GpuLayers = 99,
    [string]$Lora = "",
    [double]$LoraScale = 1.0,
    [string[]]$ExtraArgs = @(),
    [int]$TimeoutSec = 300,
    [switch]$Foreground,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

# Model: -Model, then $env:INKLING_MODEL, then <repo>\models\
if (-not $Model) { $Model = Join-Path $Root "models\Inkling-2-Mini-IQ4_NL.gguf" }

# Server: -ServerExe, then $env:LLAMA_SERVER, then <repo>\bin\, then PATH
if (-not $ServerExe) {
    $local = Join-Path $Root "bin\llama-server.exe"
    if (Test-Path $local) {
        $ServerExe = $local
    } else {
        $cmd = Get-Command llama-server -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($cmd) { $ServerExe = $cmd.Source }
    }
}

if (-not $ServerExe -or -not (Test-Path $ServerExe)) {
    throw "llama-server not found. Pass -ServerExe, set LLAMA_SERVER, put it in $Root\bin, or add it to PATH."
}
if (-not (Test-Path $Model)) {
    throw "Model GGUF not found at $Model. Pass -Model or set INKLING_MODEL (Inkling-2-Mini-IQ4_NL.gguf from ggml-org/Inkling-2-Mini-GGUF)."
}
$ServerExe = (Resolve-Path $ServerExe).Path
$Model = (Resolve-Path $Model).Path

$argList = @(
    "-m", $Model,
    "-ngl", "$GpuLayers",
    "-c", "$Ctx",
    "-np", "$Parallel",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--flash-attn", "on",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--alias", $(if ($Lora) { "inkling-2-mini-lora" } else { "inkling-2-mini-base" })
)

if ($Lora) {
    if (-not (Test-Path $Lora)) { throw "LoRA not found at $Lora" }
    $argList += @("--lora-scaled", "$((Resolve-Path $Lora).Path):$LoraScale")
}
$argList += $ExtraArgs

# Start-Process does not quote array elements, so quote paths that contain spaces.
$quoted = @($argList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } })

if ($DryRun) {
    Write-Host "`"$ServerExe`" $($quoted -join ' ')"
    exit 0
}

# Reuse a healthy server on this port
try {
    $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2
    if ($h.status -eq "ok") {
        Write-Host "A server is already healthy on http://127.0.0.1:$Port (its model and flags were not checked)." -ForegroundColor Yellow
        exit 0
    }
} catch {}

if ($Foreground) {
    & $ServerExe @argList
    exit $LASTEXITCODE
}

$LogDir = Join-Path $Root "logs"
$ErrLog = Join-Path $LogDir "server.err.log"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Write-Host "Launching llama-server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $ServerExe -ArgumentList $quoted -RedirectStandardOutput (Join-Path $LogDir "server.log") -RedirectStandardError $ErrLog -PassThru -WindowStyle Hidden

$deadline = (Get-Date).AddSeconds($TimeoutSec)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 1
    if ($proc.HasExited) {
        Write-Host "Server exited with code $($proc.ExitCode). Tail of stderr:" -ForegroundColor Red
        Get-Content $ErrLog -Tail 30
        exit 1
    }
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($h.status -eq "ok") {
            Write-Host "Ready. PID=$($proc.Id) | API: http://127.0.0.1:$Port/v1" -ForegroundColor Green
            exit 0
        }
    } catch {}
}

Write-Host "Timed out after $TimeoutSec s (PID=$($proc.Id) still running). Check $LogDir." -ForegroundColor Yellow
exit 1
