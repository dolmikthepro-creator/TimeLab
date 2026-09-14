$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$asOfUtc = [DateTime]::UtcNow.ToString("yyyy-MM-dd")
$newsPath = Join-Path $PSScriptRoot "high_impact_news.csv"
$newsArguments = @()
if (Test-Path -LiteralPath $newsPath) {
    $newsArguments = @("--news-csv", $newsPath)
}

& py -3.14 (Join-Path $PSScriptRoot "frozen_sweep_forward_monitor.py") `
    --cache-root (Join-Path $projectRoot "x64\Release\data\mt5_cache") `
    --costs (Join-Path $PSScriptRoot "ic_markets_symbol_costs_2026-08-21.json") `
    --frozen-spec (Join-Path $PSScriptRoot "institutional_sweep_v2_2026-09-02_frozen.json") `
    --output-dir (Join-Path $PSScriptRoot "forward_monitor_live") `
    --monitor-start "2026-09-02" `
    --as-of $asOfUtc `
    --target-confirmed 50 `
    --refresh-mt5 `
    @newsArguments

if ($LASTEXITCODE -ne 0) {
    throw "Frozen sweep monitor failed with exit code $LASTEXITCODE"
}

& py -3.14 (Join-Path $PSScriptRoot "frozen_sweep_shadow_monitor.py") `
    --base-output-dir (Join-Path $PSScriptRoot "forward_monitor_live") `
    --frozen-spec (Join-Path $PSScriptRoot "sweep_shadow_candidates_2026-09-03.json") `
    --output-dir (Join-Path $PSScriptRoot "forward_monitor_shadow_v3") `
    --as-of $asOfUtc

if ($LASTEXITCODE -ne 0) {
    throw "Frozen sweep shadow monitor failed with exit code $LASTEXITCODE"
}

& py -3.14 (Join-Path $PSScriptRoot "frozen_sweep_shadow_monitor.py") `
    --base-output-dir (Join-Path $PSScriptRoot "forward_monitor_live") `
    --frozen-spec (Join-Path $PSScriptRoot "sweep_shadow_candidate_v4_2026-09-03.json") `
    --output-dir (Join-Path $PSScriptRoot "forward_monitor_shadow_v4_upper") `
    --as-of $asOfUtc

if ($LASTEXITCODE -ne 0) {
    throw "Frozen sweep v4 upper shadow monitor failed with exit code $LASTEXITCODE"
}
