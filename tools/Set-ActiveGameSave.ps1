# Promote a verified fresh-format runtime save to the active persistent root.
# Preserve the source so the session remains usable if promotion fails.
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$Source,
    [switch]$RemoveLegacy
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$manifest = Get-Content -Raw -LiteralPath (Join-Path $root 'runner-manifest.json') | ConvertFrom-Json
$build = [IO.Path]::GetFullPath($manifest.defaults.out_root, $root)
if ($env:PC_COMPAT_GAMESAVE_DIR) {
    $dest = [IO.Path]::GetFullPath($env:PC_COMPAT_GAMESAVE_DIR, $root)
} else {
    $packageId = if ($env:PC_COMPAT_PACKAGE_ID) { $env:PC_COMPAT_PACKAGE_ID } else { $manifest.mapped.package_id }
    if ($packageId -notmatch '^[A-Za-z0-9_-]{1,32}$' -or
        $packageId -match '^(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])$') {
        throw "Invalid local package ID: $packageId"
    }
    if (-not $env:LOCALAPPDATA) { throw 'LOCALAPPDATA is required for the default save root.' }
    $dest = Join-Path $env:LOCALAPPDATA "BoxPCXS/$packageId/gamesave"
}
$destParent = Split-Path -Parent $dest
$src = [IO.Path]::GetFullPath($Source, $root)
if (-not $src.StartsWith($build + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
    (Split-Path $src -Leaf) -ne 'gamesave') { throw 'Source must be a runner/build session gamesave directory.' }
if (Get-Process game_scarlett_master,boxpcxs-host -ErrorAction SilentlyContinue) { throw 'Stop the title before changing saves.' }

function Get-SaveHashes([string]$Path) {
    $ns = Join-Path $Path '__gs_namespaces'
    if (-not (Test-Path -LiteralPath $ns -PathType Container)) { throw "Missing namespace: $Path" }
    $validated = 0
    foreach ($user in Get-ChildItem -LiteralPath $ns -Directory) {
        foreach ($title in Get-ChildItem -LiteralPath $user.FullName -Directory) {
            foreach ($name in @('Player','SettingsProfileSettings')) {
                $container = Join-Path $title.FullName $name
                $gen = (Get-Content -LiteralPath (Join-Path $container '__gs_current') -Raw).Trim()
                if ($gen -notmatch '^__gs_gen_[0-9]+_[0-9]+$') { throw "Invalid generation: $gen" }
                foreach ($file in @('Save%20Game%20Data','Save%20Game%20Header','__gs_container.meta')) {
                    $item = Get-Item -LiteralPath (Join-Path (Join-Path $container $gen) $file)
                    if ($item.Length -le 0) { throw "Empty save file: $($item.FullName)" }
                }
                $validated++
            }
        }
    }
    if ($validated -lt 2) { throw 'Missing player/settings containers.' }
    $hashes = @{}
    foreach ($item in Get-ChildItem -LiteralPath $Path -Recurse -File -Force) {
        $hashes[$item.FullName.Substring($Path.Length+1)] = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash
    }
    return $hashes
}
function Assert-Same($A,$B) {
    if ($A.Count -ne $B.Count) { throw 'File count mismatch.' }
    foreach ($key in $A.Keys) { if ($B[$key] -ne $A[$key]) { throw "Save hash mismatch: $key" } }
}

$expected = Get-SaveHashes $src
if ((Test-Path -LiteralPath $dest) -and (Test-Path -LiteralPath (Join-Path $dest '__gs_namespaces'))) {
    throw 'Normal save root already contains new-format data; refusing to replace it.'
}
if ((Test-Path -LiteralPath $dest) -and -not $RemoveLegacy) { throw 'Use -RemoveLegacy to explicitly discard the old-format root.' }
if (-not $PSCmdlet.ShouldProcess($dest, "Promote $($expected.Count) verified files from $src")) { return }
New-Item -ItemType Directory -Force -Path $destParent | Out-Null
$stage = Join-Path $destParent ('.gamesave-stage-' + [guid]::NewGuid().ToString('N'))
$old = Join-Path $destParent ('.gamesave-old-' + [guid]::NewGuid().ToString('N'))
Copy-Item -LiteralPath $src -Destination $stage -Recurse
Assert-Same $expected (Get-SaveHashes $stage)
$hadOld = Test-Path -LiteralPath $dest
if ($hadOld) { Move-Item -LiteralPath $dest -Destination $old }
try {
    Move-Item -LiteralPath $stage -Destination $dest
    Assert-Same $expected (Get-SaveHashes $dest)
} catch {
    if ((Test-Path -LiteralPath $old) -and -not (Test-Path -LiteralPath $dest)) { Move-Item -LiteralPath $old -Destination $dest }
    throw
}
if ($hadOld) { Write-Host "Previous data retained at $old" }
Write-Host "Active save verified: $dest ($($expected.Count) SHA256-matched files); previous session copy retained."
