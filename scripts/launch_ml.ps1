param(
    [string]$Url = "http://127.0.0.1:8089",
    [ValidateSet("ml", "audit", "code", "macos", "raw")]
    [string]$Mode = "ml",
    [ValidateSet("none", "minimal", "low", "medium", "high", "xhigh", "max")]
    [string]$Effort = "high",
    [switch]$Verify,
    [switch]$Plato,
    [switch]$Contrast,
    [switch]$Ghc,
    [switch]$HideThink,
    [string[]]$AuditDir = @(),
    [string[]]$Kb = @()
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }

# Auto-start local server if targeting default local port 8089
if ($Url -eq "http://127.0.0.1:8089") {
    & (Join-Path $PSScriptRoot "start_server.ps1") -Port 8089
}

$argsList = @((Join-Path $PSScriptRoot "ml_harness.py"), "--url", $Url, "--mode", $Mode, "--effort", $Effort)
if ($Verify) { $argsList += "--verify" }
if ($Plato) { $argsList += "--plato" }
if ($Contrast) { $argsList += "--contrast" }
if ($Ghc) { $argsList += "--ghc" }
if ($HideThink) { $argsList += "--hide-think" }
foreach ($d in $AuditDir) { $argsList += @("--audit-dir", $d) }
foreach ($k in $Kb) { $argsList += @("--kb", $k) }

& $Py @argsList
