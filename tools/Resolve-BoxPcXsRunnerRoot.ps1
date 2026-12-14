#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$ExplicitRoot,
    [string]$RequireRelativePath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$viceBoxRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $viceBoxRoot

$candidates = [System.Collections.Generic.List[string]]::new()
if (-not [string]::IsNullOrWhiteSpace($ExplicitRoot)) {
    $candidates.Add($ExplicitRoot)
}
if (-not [string]::IsNullOrWhiteSpace($env:BOXPCXS_RUNNER_ROOT)) {
    $candidates.Add($env:BOXPCXS_RUNNER_ROOT)
}
$candidates.Add((Join-Path $projectRoot 'boxpcxs\tools\runner'))
$candidates.Add((Join-Path $projectRoot 'boxpcxs-runner'))

foreach ($cand in $candidates) {
    if (-not (Test-Path -LiteralPath $cand -PathType Container)) {
        continue
    }
    $full = (Resolve-Path -LiteralPath $cand).ProviderPath
    if ($RequireRelativePath) {
        $probe = Join-Path $full $RequireRelativePath
        if (-not (Test-Path -LiteralPath $probe)) {
            continue
        }
    }
    return $full
}

$reqMsg = if ($RequireRelativePath) { " containing '$RequireRelativePath'" } else { '' }
throw "Unable to locate boxpcxs-runner root$reqMsg. Set BOXPCXS_RUNNER_ROOT, place 'boxpcxs/tools/runner' in the compatibility checkout, or place sibling 'boxpcxs-runner' next to '$viceBoxRoot'."
