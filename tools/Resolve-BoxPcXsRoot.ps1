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
if (-not [string]::IsNullOrWhiteSpace($env:BOXPCXS_ROOT)) {
    $candidates.Add($env:BOXPCXS_ROOT)
}
$candidates.Add((Join-Path $projectRoot 'boxpcxs'))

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
throw "Unable to locate boxpcxs root$reqMsg. Set BOXPCXS_ROOT or place sibling 'boxpcxs' next to '$viceBoxRoot'."
