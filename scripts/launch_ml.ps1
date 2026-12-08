param(
    [string]$Url = "http://127.0.0.1:8089",
    [ValidateSet("ml", "audit", "code", "macos", "raw")]
    [string]$Mode = "ml",
    [ValidateSet("none", "minimal", "low", "medium", "high", "xhigh", "max")]
    [string]$Effort = "high",
    [ValidateSet("humaneval", "bcb", "kb")]
    [string]$Preset,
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
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$argsList = @((Join-Path $Root "src\ml_harness.py"), "--url", $Url, "--mode", $Mode)
# Pass --effort only when asked, so it does not override a preset (kb uses effort=low).
if ($PSBoundParameters.ContainsKey("Effort")) { $argsList += @("--effort", $Effort) }
if ($Preset) { $argsList += @("--preset", $Preset) }
if ($Verify) { $argsList += "--verify" }
if ($Plato) { $argsList += "--plato" }
if ($Contrast) { $argsList += "--contrast" }
if ($Ghc) { $argsList += "--ghc" }
if ($HideThink) { $argsList += "--hide-think" }
foreach ($d in $AuditDir) { $argsList += @("--audit-dir", $d) }
foreach ($k in $Kb) { $argsList += @("--kb", $k) }

& $Py @argsList
