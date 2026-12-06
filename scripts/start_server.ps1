param(
    [int]$Port = 8089,
    [int]$Ctx = 16384,
    [int]$Threads = 10,
    [int]$BatchThreads = 12,
    [double]$LoraScale = 1.0,
    [switch]$NoLora,
    [switch]$Vulkan,
    [string]$GpuOffloadPattern = "\.ffn_.*_exps\.=CPU",
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$VulkanExe = Join-Path $PSScriptRoot "bin_vulkan\llama-server.exe"
$CpuExe    = Join-Path $PSScriptRoot "bin\llama-server.exe"
# Empirical benchmark: -march=native CPU (--no-repack) hits 10.4 tok/s vs 5.4-10.0 tok/s split Vulkan due to looped MoE + LoRA PCIe bounce
$UseVulkan = $Vulkan -and (Test-Path $VulkanExe)
$ServerExe = if ($UseVulkan) { $VulkanExe } else { $CpuExe }
$ModelPath = Join-Path $Root "models\inkling2_mini_iq4xs\Inkling-2-Mini-UD-IQ4_XS.gguf"
$LoraPath  = Join-Path $Root "models\abliteration_lora_mrfakename\abliteration-lora.gguf"
$LogDir    = Join-Path $PSScriptRoot "logs"
$LogFile   = Join-Path $LogDir "server.log"

if (-not (Test-Path $ServerExe)) { throw "Missing llama-server.exe at $ServerExe" }
if (-not (Test-Path $ModelPath)) { throw "Missing model GGUF at $ModelPath" }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Check if already listening on $Port
try {
    $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 -ErrorAction Stop
    if ($h.status -eq "ok") {
        Write-Host "llama-server is already running and healthy on http://127.0.0.1:$Port" -ForegroundColor Green
        exit 0
    }
} catch {}

$argList = @(
    "-m", $ModelPath,
    "-c", "$Ctx",
    "-np", "1",
    "-t", "$Threads",
    "-tb", "$BatchThreads",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--alias", "inkling-2-mini-abliterated"
)

if ($UseVulkan) {
    # Offload attention, shared FFN, embeddings & KV cache to RX 9060 XT (8 GB VRAM); keep MoE routed experts in 32 GB RAM
    $argList += @("-ngl", "99", "-ot", $GpuOffloadPattern, "-ctk", "q8_0", "-ctv", "q8_0", "--flash-attn", "on")
} else {
    $argList += @("--no-repack")
}

if (-not $NoLora) {
    if (-not (Test-Path $LoraPath)) { throw "Missing abliteration LoRA at $LoraPath" }
    $argList += @("--lora-scaled", "${LoraPath}:${LoraScale}")
}

if ($Foreground) {
    Write-Host "Starting Inkling-2-Mini (abliterated=$(-not $NoLora), scale=$LoraScale) on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    & $ServerExe @argList
    exit $LASTEXITCODE
}

Write-Host "Launching Inkling-2-Mini server in background on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
$proc = Start-Process -FilePath $ServerExe -ArgumentList $argList -RedirectStandardOutput $LogFile -RedirectStandardError (Join-Path $LogDir "server.err.log") -PassThru -WindowStyle Hidden

for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    if ($proc.HasExited) {
        Write-Host "Server exited unexpectedly with code $($proc.ExitCode). Tail of stderr:" -ForegroundColor Red
        Get-Content (Join-Path $LogDir "server.err.log") -Tail 30
        exit 1
    }
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 -ErrorAction Stop
        if ($h.status -eq "ok") {
            Write-Host "Ready! PID=$($proc.Id) | Web UI: http://127.0.0.1:$Port | API: http://127.0.0.1:$Port/v1" -ForegroundColor Green
            exit 0
        }
    } catch {}
}

Write-Host "Timed out waiting for server health on port $Port (PID=$($proc.Id)). Check $LogDir." -ForegroundColor Yellow
exit 1
