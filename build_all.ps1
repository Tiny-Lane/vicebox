#Requires -Version 7.0
[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$SkipLauncher,
    [ValidateRange(1, 256)]
    [int]$Jobs = [Math]::Min(8, [Math]::Max(1, [int]([Environment]::ProcessorCount / 2))),
    [string]$BoxPcXsRoot,
    [string]$BoxPcXsRunnerRoot,
    [string]$VsInstallPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = $PSScriptRoot
$resolveHelper = Join-Path $repoRoot 'tools\Resolve-BoxPcXsRoot.ps1'
$resolveRunnerHelper = Join-Path $repoRoot 'tools\Resolve-BoxPcXsRunnerRoot.ps1'
$compatRoot = & $resolveHelper -ExplicitRoot $BoxPcXsRoot -RequireRelativePath 'common\title_hooks_abi.h'
$runnerRoot = & $resolveRunnerHelper -ExplicitRoot $BoxPcXsRunnerRoot -RequireRelativePath 'diag\build.ps1'
Write-Host "=== vicebox build_all (BoxPcXsRoot=$compatRoot, RunnerRoot=$runnerRoot, Jobs=$Jobs) ==="

Write-Host '--- [1/3] Building title_hooks (vicebox_title_hooks.dll) ---'
$hookArgs = @{ Jobs = $Jobs; BoxPcXsRoot = $compatRoot }
if ($Clean) { $hookArgs.Clean = $true }
if ($VsInstallPath) { $hookArgs.VsInstallPath = $VsInstallPath }
& (Join-Path $repoRoot 'title_hooks\build.ps1') @hookArgs
if ($LASTEXITCODE -ne 0) { throw "title_hooks build failed ($LASTEXITCODE)." }

Write-Host '--- [2/3] Building boxpcxs-runner diag (launch_diag.exe) ---'
$diagArgs = @{ Jobs = $Jobs; BoxPcXsRoot = $compatRoot }
if ($Clean) { $diagArgs.Clean = $true }
if ($VsInstallPath) { $diagArgs.VsInstallPath = $VsInstallPath }
& (Join-Path $runnerRoot 'diag\build.ps1') @diagArgs
if ($LASTEXITCODE -ne 0) { throw "boxpcxs-runner diag build failed ($LASTEXITCODE)." }

if (-not $SkipLauncher) {
    Write-Host '--- [3/3] Building launcher_gui (PcCompatLauncher.exe) ---'
    $guiArgs = @{}
    if ($Clean) { $guiArgs.Clean = $true }
    & (Join-Path $repoRoot 'launcher_gui\build.ps1') @guiArgs
    if ($LASTEXITCODE -ne 0) { throw "launcher_gui build failed ($LASTEXITCODE)." }
} else {
    Write-Host '--- [3/3] Skipping launcher_gui (-SkipLauncher) ---'
}

Write-Host '=== vicebox build_all complete ==='
