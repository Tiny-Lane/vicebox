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

. (Join-Path $compatRoot 'tools\ModuleBuildCommon.ps1')
$vsInfo = Initialize-BoxPcXsVsEnv -CompatRoot $compatRoot -VsInstallPath $VsInstallPath -PassThru
$ninjaExe = Resolve-BoxPcXsNinja
$Jobs = Resolve-BoxPcXsBuildJobs -Jobs $Jobs

$buildDir = Reset-BoxPcXsBuildDir -BuildDir (Join-Path $PSScriptRoot 'build') -Clean:$Clean
$prefixBytes = Get-BoxPcXsMsvcDepsPrefixBytes -ClPath $vsInfo.ClPath -CacheDir $buildDir

$ninjaLines = @(
    "cflags = /nologo /showIncludes /W4 /WX /O2 /Gy /MT /EHsc /std:c++20 /I`"$($compatRoot.Replace('$', '$$'))`""
    ''
    'rule cxx'
    '  deps = msvc'
    '  command = cl.exe $cflags /Fo$out /c $in'
    '  description = CXX $in'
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
    'build vicebox_title_hooks.dll: link_dll obj\vicebox_title_hooks.obj obj\vicebox_cpu_isa_hooks.obj obj\vicebox_ffx_hooks.obj obj\vicebox_xmem_audit.obj obj\vicebox_fps_hooks.obj | ..\vicebox_title_hooks.def'
    ''
    'default vicebox_title_hooks.dll'
)
Write-BoxPcXsNinjaFileIfChanged -BuildDir $buildDir -Body ($ninjaLines -join "`n") -MsvcDepsPrefixBytes $prefixBytes
Invoke-BoxPcXsNinja -NinjaExe $ninjaExe -BuildDir $buildDir -Jobs $Jobs -Targets 'vicebox_title_hooks.dll'
