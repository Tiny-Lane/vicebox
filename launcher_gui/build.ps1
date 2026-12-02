[CmdletBinding()]
param(
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

$projectDir = $PSScriptRoot
$projectFile = Join-Path $projectDir 'PcCompatLauncher.csproj'
$outputExe = Join-Path $projectDir 'bin\Release\net9.0-windows\PcCompatLauncher.exe'

if (-not (Test-Path -LiteralPath $projectFile -PathType Leaf)) {
    throw "Project file not found: $projectFile"
}

if ($Clean) {
    & dotnet clean $projectFile -c Release --nologo
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

& dotnet build $projectFile -c Release --nologo
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $outputExe -PathType Leaf)) {
    throw "Expected output executable was not produced: $outputExe"
}

$exeInfo = Get-Item -LiteralPath $outputExe
Write-Host ("Built {0} ({1} bytes)" -f $exeInfo.FullName, $exeInfo.Length)
