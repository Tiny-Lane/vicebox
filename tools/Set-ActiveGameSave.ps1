# Promote a verified fresh-format runtime save to the normal runner directory.
# No old-format import. Never remove the source until the destination verifies.
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$Source,
    [switch]$RemoveLegacy
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$work = Join-Path $root 'runner/work'
$build = Join-Path $root 'runner/build'
$dest = Join-Path $work 'pc_compat_gamesave'
$src = [IO.Path]::GetFullPath((Join-Path $root $Source))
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
if (-not $PSCmdlet.ShouldProcess($dest, "Promote $($expected.Count) verified files from $src and remove old-format root")) { return }
$stage = Join-Path $work ('.gamesave-stage-' + [guid]::NewGuid().ToString('N'))
$old = Join-Path $work ('.gamesave-old-' + [guid]::NewGuid().ToString('N'))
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
if ($hadOld) { Remove-Item -LiteralPath $old -Recurse -Force }
# Keep the successful session's source as evidence/backup. Only delete
# empty isolated save trees belonging to prior Batch 3 attempts.
foreach ($dir in Get-ChildItem -LiteralPath $build -Directory -Filter 'verify_b3_*') {
    $candidate = Join-Path $dir.FullName 'gamesave'
    if ($candidate -eq $src -or -not (Test-Path -LiteralPath $candidate -PathType Container)) { continue }
    if (@(Get-ChildItem -LiteralPath $candidate -Recurse -File -Force | Where-Object { $_.Name -ne '__gs_lock' }).Count -eq 0) {
        Remove-Item -LiteralPath $candidate -Recurse -Force
        Write-Host "Removed empty test save: $candidate"
    }
}
Write-Host "Active save verified: $dest ($($expected.Count) SHA256-matched files); previous session copy retained."
