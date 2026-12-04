[CmdletBinding()]
param(
    [string]$GameRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..\..')).ProviderPath,
    [string]$OutDir = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'cache\translated_shaders_rtx4070'),
    [string]$PackName = 'shaders_rtx4070.pcshp',
    [string]$MeshPairs,
    [switch]$NoAutoLinkMeshDepth,
    [switch]$AutoLinkMeshSuffix,
    [switch]$RectGs,
    [string]$RectPairs,
    [switch]$HalfViews,
    [switch]$NoBvhEmptyBranch,
    [switch]$HwRt,
    [switch]$NoHwRt,
    [string]$ShaderOpt,
    [string]$FilterHashes,
    [int]$MaxWave = 32,
    [switch]$Rdna,
    [int]$ViewHeapLimit = 999999,
    [Alias('RawViews')]
    [uint32]$RawViewsBase = 0,
    [ValidateRange(0, 64)]
    [int]$Jobs = 0,
    [switch]$SkipValidate,
    [switch]$BuildOnly
)

$ErrorActionPreference = 'Stop'
if ($Jobs -le 0) {
    $Jobs = [Math]::Clamp([int][Math]::Floor([Environment]::ProcessorCount / 2), 2, 32)
}
$toolDir = $PSScriptRoot
$cargo = (Get-Command cargo.exe -ErrorAction Stop).Source
$pairManifest = if ($MeshPairs -and -not $BuildOnly) {
    (Resolve-Path -LiteralPath $MeshPairs -ErrorAction Stop).ProviderPath
}
$rectPairManifest = if ($RectPairs -and -not $BuildOnly) {
    (Resolve-Path -LiteralPath $RectPairs -ErrorAction Stop).ProviderPath
}
$filterHashPath = if ($FilterHashes -and -not $BuildOnly) {
    (Resolve-Path -LiteralPath $FilterHashes -ErrorAction Stop).ProviderPath
}

Push-Location $toolDir
try {
    Write-Host '[shader_cache_transcoder] Building release binary (--offline)...'
    & $cargo build --release --offline --jobs $Jobs --bin pc_compat_shader_transcoder
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    if ($BuildOnly) { return }

    $exe = Join-Path $toolDir 'target\release\pc_compat_shader_transcoder.exe'
    $effectiveViewHeapLimit = if ($RawViewsBase -gt 0 -and -not $PSBoundParameters.ContainsKey('ViewHeapLimit')) {
        $RawViewsBase - 1
    } else {
        $ViewHeapLimit
    }
    $cliArgs = @(
        '--out', $OutDir,
        '--pack-name', $PackName,
        '--max-wave', "$MaxWave",
        '--view-heap-limit', "$effectiveViewHeapLimit",
        '--jobs', "$Jobs"
    )
    if ($RawViewsBase -gt 0) { $cliArgs += @('--raw-views-base', "$RawViewsBase") }
    if ($pairManifest) { $cliArgs += @('--mesh-pairs', $pairManifest) }
    if ($NoAutoLinkMeshDepth) { $cliArgs += '--no-auto-link-mesh-depth' }
    if ($AutoLinkMeshSuffix) { $cliArgs += '--auto-link-mesh-suffix' }
    if ($RectGs) { $cliArgs += '--rect-gs' }
    if ($rectPairManifest) { $cliArgs += @('--rect-pairs', $rectPairManifest) }
    if ($HalfViews) { $cliArgs += '--half-views' }
    if ($NoBvhEmptyBranch) { $cliArgs += '--no-bvh-empty-branch' }
    if ($HwRt) { $cliArgs += '--hw-rt' }
    if ($NoHwRt) { $cliArgs += '--no-hw-rt' }
    if ($ShaderOpt) { $cliArgs += @('--shader-opt', $ShaderOpt) }
    if ($filterHashPath) { $cliArgs += @('--filter-hashes', $filterHashPath) }
    if ($Rdna) { $cliArgs += '--rdna' }
    if (-not $SkipValidate) { $cliArgs += '--validate' }

    $inputs = @(
        (Join-Path $GameRoot 'shaders.rpf'),
        (Join-Path $GameRoot 'game_scarlett_master.exe'),
        (Join-Path $GameRoot 'XboxBvhBuilder.dll'),
        (Join-Path $GameRoot 'amd_fidelityfx_upscaler_xbox.dll')
    )
    foreach ($f in $inputs) {
        if (Test-Path $f) { $cliArgs += $f }
    }

    Write-Host "[shader_cache_transcoder] Running offline translation -> $OutDir\$PackName"
    & $exe @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "transcoder failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
