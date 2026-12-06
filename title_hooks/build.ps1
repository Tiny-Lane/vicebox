#Requires -Version 7.0
[CmdletBinding()]
param(
    [switch]$Clean,
    [ValidateRange(1, 256)]
    [int]$Jobs = [Math]::Min(8, [Math]::Max(1, [int]([Environment]::ProcessorCount / 2))),
    [string]$BoxPcXsRoot,
    [string]$VsInstallPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$viceBoxRoot = Split-Path -Parent $PSScriptRoot
$resolveHelper = Join-Path $viceBoxRoot 'tools\Resolve-BoxPcXsRoot.ps1'
$compatRoot = & $resolveHelper -ExplicitRoot $BoxPcXsRoot -RequireRelativePath 'common\title_hooks_abi.h'

$vsHelper = Join-Path $compatRoot 'tools\Import-VsDevEnv.ps1'
if (-not (Test-Path -LiteralPath $vsHelper -PathType Leaf)) {
    throw "Missing VS environment helper: $vsHelper"
}
$vsArgs = @{ PassThru = $true }
if ($VsInstallPath) { $vsArgs.VsInstallPath = $VsInstallPath }
$null = & $vsHelper @vsArgs

$ninjaCmd = Get-Command 'ninja.exe' -ErrorAction SilentlyContinue
if (-not $ninjaCmd) { $ninjaCmd = Get-Command 'ninja' -ErrorAction SilentlyContinue }
if (-not $ninjaCmd) { throw 'ninja.exe not found on PATH.' }
$ninjaExe = $ninjaCmd.Source

$buildDir = Join-Path $PSScriptRoot 'build'
if ($Clean -and (Test-Path -LiteralPath $buildDir -PathType Container)) {
    Remove-Item -LiteralPath $buildDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$ninjaLines = @(
    'ninja_required_version = 1.5'
    "cflags = /nologo /W4 /WX /O2 /Gy /MT /EHsc /std:c++20 /I`"$compatRoot`""
    ''
    'rule cxx'
    '  command = cl.exe $cflags /Fo$out /c $in'
    '  description = CXX $in'
    ''
    'rule asm'
    '  command = ml64.exe /nologo /Fo$out /c $in'
    '  description = ASM $in'
    ''
    'rule link_dll'
    '  command = link.exe /nologo /DLL /OPT:REF /INCREMENTAL:NO /DEF:..\vicebox_title_hooks.def /OUT:$out @$out.rsp kernel32.lib'
    '  rspfile = $out.rsp'
    '  rspfile_content = $in_newline'
    '  description = LINK $out'
    ''
    'build obj\vicebox_title_hooks.obj: cxx ..\vicebox_title_hooks.cpp'
    'build obj\vicebox_cpu_isa_hooks.obj: cxx ..\vicebox_cpu_isa_hooks.cpp'
    'build obj\vicebox_ffx_hooks.obj: cxx ..\vicebox_ffx_hooks.cpp'
    'build obj\vicebox_xmem_audit.obj: cxx ..\vicebox_xmem_audit.cpp'
    'build obj\vicebox_fps_hooks.obj: cxx ..\vicebox_fps_hooks.cpp'
    'build obj\vicebox_pack_clwb.obj: cxx ..\vicebox_pack_clwb.cpp'
    'build obj\vicebox_pack_clwb_trampoline.obj: asm ..\vicebox_pack_clwb_trampoline.asm'
    'build vicebox_title_hooks.dll: link_dll obj\vicebox_title_hooks.obj obj\vicebox_cpu_isa_hooks.obj obj\vicebox_ffx_hooks.obj obj\vicebox_xmem_audit.obj obj\vicebox_fps_hooks.obj obj\vicebox_pack_clwb.obj obj\vicebox_pack_clwb_trampoline.obj'
    ''
    'default vicebox_title_hooks.dll'
)
[System.IO.File]::WriteAllText((Join-Path $buildDir 'build.ninja'), ($ninjaLines -join [Environment]::NewLine) + [Environment]::NewLine, [System.Text.Encoding]::ASCII)

$jobsLimit = [Math]::Max(1, [Environment]::ProcessorCount - 1)
$Jobs = [Math]::Min($Jobs, $jobsLimit)
& $ninjaExe -C $buildDir -j $Jobs vicebox_title_hooks.dll
if ($LASTEXITCODE -ne 0) {
    throw "Ninja build failed for vicebox_title_hooks.dll with exit code $LASTEXITCODE."
}
