param(
    [string]$OutZip = ""
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$unpacked = Join-Path $repoRoot 'gui\dist\artifacts\win\win-unpacked'
$jar = Join-Path $unpacked 'slimevr.jar'
$asar = Join-Path $unpacked 'resources\app.asar'
$asarUnpacked = Join-Path $unpacked 'resources\app.asar.unpacked'

if (-not (Test-Path $jar))  { throw "Missing $jar (build :server:desktop:shadowJar and electron-builder first)" }
if (-not (Test-Path $asar)) { throw "Missing $asar (build gui and electron-builder first)" }

$stage = Join-Path $repoRoot 'dist\SlimeVR-SHARK-Windows-ZeroTrace-Portable'
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path (Join-Path $stage 'resources') | Out-Null

Copy-Item (Join-Path $PSScriptRoot 'Start_SlimeVR_Beta.cmd') $stage -Force
Copy-Item (Join-Path $PSScriptRoot 'README_FIRST.txt') $stage -Force
Copy-Item (Join-Path $PSScriptRoot 'resources\launch_beta.ps1') (Join-Path $stage 'resources') -Force
Copy-Item (Join-Path $repoRoot 'LICENSE-MIT') $stage -Force
Copy-Item (Join-Path $repoRoot 'LICENSE-APACHE') $stage -Force
Copy-Item $jar $stage -Force
Copy-Item $asar (Join-Path $stage 'resources') -Force
if (Test-Path $asarUnpacked) {
    Copy-Item -Recurse $asarUnpacked (Join-Path $stage 'resources') -Force
}

if ([string]::IsNullOrWhiteSpace($OutZip)) {
    $OutZip = Join-Path $repoRoot 'dist\SlimeVR-SHARK-Windows-ZeroTrace-Portable.zip'
}
$outDir = Split-Path -Parent $OutZip
if (-not (Test-Path $outDir)) { New-Item -ItemType Directory -Force -Path $outDir | Out-Null }
if (Test-Path $OutZip) { Remove-Item -Force $OutZip }

Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $OutZip -Force
Write-Host "Built zero-trace portable: $OutZip ($((Get-Item $OutZip).Length) bytes)"
