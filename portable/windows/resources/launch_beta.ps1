[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PortableRoot
)

$ErrorActionPreference = 'Stop'

function Fail-Friendly([string]$Message) {
    Write-Host ""
    Write-Host "[ERROR] $Message" -ForegroundColor Red
    exit 1
}

function Test-PortsFree {
    $ipProps = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties()
    $tcpPorts = @($ipProps.GetActiveTcpListeners() | ForEach-Object { $_.Port })
    $udpPorts = @($ipProps.GetActiveUdpListeners() | ForEach-Object { $_.Port })
    $busy = @()
    if ($tcpPorts -contains 21110) { $busy += 'TCP 21110 (SolarXR)' }
    if ($tcpPorts -contains 21111) { $busy += 'TCP 21111 (IK Sideband)' }
    if ($udpPorts -contains 6969)  { $busy += 'UDP 6969 (Trackers)' }
    if ($busy.Count -gt 0) {
        Fail-Friendly ("Another SlimeVR Server is currently running (" + ($busy -join ', ') + ").`nPlease close normal SlimeVR completely (check the system tray icon) and double-click Start_SlimeVR_Beta.cmd again.")
    }
}

function Get-StockCandidates {
    $cands = New-Object System.Collections.Generic.List[string]
    $cands.Add('C:\Program Files (x86)\SlimeVR Server')
    $cands.Add('C:\Program Files\SlimeVR Server')

    $uninstRoots = @(
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
    )
    foreach ($root in $uninstRoots) {
        Get-ItemProperty $root -ErrorAction SilentlyContinue | Where-Object {
            $_.DisplayName -like '*SlimeVR*' -and $_.InstallLocation
        } | ForEach-Object {
            $cands.Add($_.InstallLocation.TrimEnd('\'))
        }
    }

    $steamKey = Get-ItemProperty 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue
    if ($steamKey -and $steamKey.SteamPath) {
        $steamMain = ($steamKey.SteamPath -replace '/', '\').TrimEnd('\')
        $cands.Add("$steamMain\steamapps\common\SlimeVR\x64\SlimeVR")
        $vdf = "$steamMain\steamapps\libraryfolders.vdf"
        if (Test-Path $vdf) {
            $vdfMatches = Select-String -Path $vdf -Pattern '"path"\s+"(.+?)"' -AllMatches
            foreach ($m in $vdfMatches.Matches) {
                $lib = ($m.Groups[1].Value -replace '\\\\', '\').TrimEnd('\')
                $cands.Add("$lib\steamapps\common\SlimeVR\x64\SlimeVR")
            }
        }
    }

    return $cands | Select-Object -Unique
}

function Find-StockSlimeVR {
    $foundTauri = $null
    $foundMissingJre = $null
    foreach ($dir in (Get-StockCandidates)) {
        if (-not $dir -or -not (Test-Path $dir)) { continue }
        $exe = Join-Path $dir 'slimevr.exe'
        if (-not (Test-Path $exe)) { continue }
        $isElectron = (Test-Path (Join-Path $dir 'icudtl.dat')) -and (Test-Path (Join-Path $dir 'resources.pak'))
        if (-not $isElectron) {
            if (-not $foundTauri) { $foundTauri = $dir }
            continue
        }
        $javaExe = Join-Path $dir 'jre\bin\java.exe'
        if (-not (Test-Path $javaExe)) {
            if (-not $foundMissingJre) { $foundMissingJre = $dir }
            continue
        }
        $relFile = Join-Path $dir 'jre\release'
        if (Test-Path $relFile) {
            $relText = Get-Content $relFile -Raw -ErrorAction SilentlyContinue
            if ($relText -match 'JAVA_VERSION="(\d+)') {
                if ([int]$Matches[1] -lt 17) {
                    if (-not $foundMissingJre) { $foundMissingJre = $dir }
                    continue
                }
            }
        }
        return $dir
    }

    if ($foundTauri) {
        Fail-Friendly "Found SlimeVR at '$foundTauri', but it is an older Tauri release (< v18). Please update stock SlimeVR (v18+ / v21.1.0) at 'C:\Program Files (x86)\SlimeVR Server\' and retry."
    }
    if ($foundMissingJre) {
        Fail-Friendly "Found Electron SlimeVR at '$foundMissingJre', but bundled Java 17+ was not found at 'jre\bin\java.exe'."
    }
    Fail-Friendly "Could not find a stock SlimeVR installation (checked 'C:\Program Files (x86)\SlimeVR Server\slimevr.exe' + 'jre\bin\java.exe', Registry, and Steam). Please install stock SlimeVR v21.1.0+ first."
}

function Sync-FileIfChanged([string]$Src, [string]$Dst) {
    if (-not (Test-Path $Src)) { return }
    $srcInfo = Get-Item $Src
    if (Test-Path $Dst) {
        $dstInfo = Get-Item $Dst
        if ($srcInfo.Length -eq $dstInfo.Length -and $srcInfo.LastWriteTimeUtc -eq $dstInfo.LastWriteTimeUtc) {
            return
        }
    }
    $parent = Split-Path -Parent $Dst
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Copy-Item -Path $Src -Destination $Dst -Force
}

function Sync-DirectoryTree([string]$SrcDir, [string]$DstDir) {
    if (-not (Test-Path $SrcDir)) { return }
    Get-ChildItem -Path $SrcDir -Recurse -File | ForEach-Object {
        $rel = $_.FullName.Substring($SrcDir.Length).TrimStart('\')
        Sync-FileIfChanged $_.FullName (Join-Path $DstDir $rel)
    }
}

function Convert-VrConfigCleanPortable([string]$RawText) {
    $useCrLf = $RawText.Contains("`r`n")
    $nl = if ($useCrLf) { "`r`n" } else { "`n" }
    $lines = $RawText -split "\r?\n"

    $trackersLines = New-Object System.Collections.Generic.List[string]
    $skeletonOffsetsLines = New-Object System.Collections.Generic.List[string]
    $skeletonHmdHeight = $null
    $tapLines = New-Object System.Collections.Generic.List[string]
    $modelVersionLine = 'modelVersion: "15"'

    $allowedTapKeys = @{
        'yawResetTaps'         = $true
        'yawResetTracker'      = $true
        'yawResetEnabled'      = $true
        'fullResetEnabled'     = $true
        'mountingResetEnabled' = $true
        'fullResetTaps'        = $true
        'fullResetTracker'     = $true
        'mountingResetTaps'    = $true
        'mountingResetTracker' = $true
    }
    $seenTapKeys = @{}

    $section = ''
    $inSkelOffsets = $false
    $skelOffsetsIndent = -1

    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i]
        $trimmed = $line.Trim()

        if ($trimmed -eq '---' -or $trimmed -eq '...') {
            $section = ''
            $inSkelOffsets = $false
            continue
        }

        if ($line -match '^([A-Za-z0-9_]+)\s*:(.*)$') {
            $topKey = $Matches[1]
            $topRest = $Matches[2]
            $inSkelOffsets = $false
            $skelOffsetsIndent = -1
            if ($topKey -eq 'modelVersion') {
                $modelVersionLine = $line.TrimEnd()
                $section = ''
            } elseif ($topKey -eq 'trackers') {
                $trackersLines.Clear()
                $trackersLines.Add($line.TrimEnd())
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'trackers' } else { '' }
            } elseif ($topKey -eq 'skeleton') {
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'skeleton' } else { '' }
            } elseif ($topKey -eq 'tapDetection') {
                $section = if ($topRest.Trim() -eq '' -or $topRest.Trim().StartsWith('#')) { 'tapDetection' } else { '' }
            } else {
                $section = ''
            }
            continue
        }

        if ($trimmed -eq '' -or $trimmed.StartsWith('#')) {
            continue
        }

        if ($section -eq 'trackers') {
            $trackersLines.Add($line.TrimEnd())
        } elseif ($section -eq 'skeleton') {
            $indent = $line.Length - $line.TrimStart(' ').Length
            if ($inSkelOffsets) {
                if ($indent -gt $skelOffsetsIndent) {
                    $skeletonOffsetsLines.Add($line.TrimEnd())
                    continue
                }
                $inSkelOffsets = $false
            }
            if ($line -match '^(\s+)offsets\s*:(.*)$') {
                $offIndent = $Matches[1].Length
                $offRest = $Matches[2].Trim()
                $skeletonOffsetsLines.Clear()
                $skeletonOffsetsLines.Add($line.TrimEnd())
                if ($offRest -eq '' -or $offRest.StartsWith('#')) {
                    $inSkelOffsets = $true
                    $skelOffsetsIndent = $offIndent
                }
            } elseif ($line -match '^\s+hmdHeight\s*:\s*(\S+.*)$') {
                $skeletonHmdHeight = '  hmdHeight: ' + $Matches[1].Trim()
            }
        } elseif ($section -eq 'tapDetection') {
            if ($line -match '^\s+([A-Za-z0-9_]+)\s*:\s*(.*)$') {
                $tk = $Matches[1]
                $tv = $Matches[2].Trim()
                if ($allowedTapKeys.ContainsKey($tk) -and -not $seenTapKeys.ContainsKey($tk)) {
                    $seenTapKeys[$tk] = $true
                    $tapLines.Add("  ${tk}: ${tv}")
                }
            }
        }
    }

    $out = New-Object System.Collections.Generic.List[string]
    $out.Add('---')
    $out.Add('filters:')
    $out.Add('  type: "none"')
    $out.Add('  amount: 0.0')
    $out.Add('tapDetection:')
    $out.Add('  yawResetDelay: 2.0')
    foreach ($tl in $tapLines) { $out.Add($tl) }
    if ($skeletonOffsetsLines.Count -gt 0 -or $null -ne $skeletonHmdHeight) {
        $out.Add('skeleton:')
        foreach ($sl in $skeletonOffsetsLines) { $out.Add($sl) }
        if ($null -ne $skeletonHmdHeight) { $out.Add($skeletonHmdHeight) }
    }
    foreach ($trl in $trackersLines) { $out.Add($trl) }
    $out.Add($modelVersionLine)
    return ($out -join $nl) + $nl
}

function Convert-IkHeadingConfigPortable([string]$RawText) {
    $useCrLf = $RawText.Contains("`r`n")
    $nl = if ($useCrLf) { "`r`n" } else { "`n" }
    $lines = $RawText -split "\r?\n"
    $out = New-Object System.Collections.Generic.List[string]
    $sawGuard = $false
    foreach ($line in $lines) {
        if ($line -match '^(\s*)poseDisagreementGuardEnabled\s*:') {
            $out.Add(($Matches[1]) + 'poseDisagreementGuardEnabled: false')
            $sawGuard = $true
        } else {
            $out.Add($line)
        }
    }
    if (-not $sawGuard) {
        while ($out.Count -gt 0 -and $out[$out.Count - 1] -eq '') { $out.RemoveAt($out.Count - 1) }
        $out.Add('poseDisagreementGuardEnabled: false')
    }
    return ($out -join $nl).TrimEnd("`r", "`n") + $nl
}

# 1. Verify SlimeVR ports are free
Test-PortsFree

# 2. Verify payload files exist
$customJar = Join-Path $PortableRoot 'slimevr.jar'
$srcResources = Join-Path $PortableRoot 'resources'
$srcAsar = Join-Path $srcResources 'app.asar'
if (-not (Test-Path $customJar)) { Fail-Friendly "Missing custom slimevr.jar at '$customJar'." }
if (-not (Test-Path $srcAsar))   { Fail-Friendly "Missing custom resources\app.asar at '$srcAsar'." }

# 3. Locate stock Electron SlimeVR + JRE (read-only)
$stockDir = Find-StockSlimeVR
Write-Host "Using stock SlimeVR runtime (read-only): $stockDir"

# 4. Sync EV-signed Electron runtime into .runtime\
$runtimeDir = Join-Path $PortableRoot '.runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

$patterns = @('slimevr.exe', '*.dll', '*.pak', '*.dat', '*.bin', 'vk_swiftshader_icd.json')
foreach ($pat in $patterns) {
    Get-ChildItem -Path $stockDir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
        Sync-FileIfChanged $_.FullName (Join-Path $runtimeDir $_.Name)
    }
}
Sync-FileIfChanged (Join-Path $stockDir 'SlimeVR-Bindings-Provider.exe') (Join-Path $runtimeDir 'SlimeVR-Bindings-Provider.exe')
$stockLocales = Join-Path $stockDir 'locales'
if (Test-Path $stockLocales) {
    Get-ChildItem -Path $stockLocales -Filter '*.pak' -File | ForEach-Object {
        Sync-FileIfChanged $_.FullName (Join-Path (Join-Path $runtimeDir 'locales') $_.Name)
    }
}
$dstResources = Join-Path $runtimeDir 'resources'
Sync-FileIfChanged $srcAsar (Join-Path $dstResources 'app.asar')
$srcUnpacked = Join-Path $srcResources 'app.asar.unpacked'
if (Test-Path $srcUnpacked) {
    Sync-DirectoryTree $srcUnpacked (Join-Path $dstResources 'app.asar.unpacked')
}

# 5. First-run only: cleanly migrate hardware/body/tap preferences into isolated data\ with verified SHARK defaults
$realSlimeDir = Join-Path $env:APPDATA 'dev.slimevr.SlimeVR'
$isoDataRoot = Join-Path $PortableRoot 'data'
$isoSlimeDir = Join-Path $isoDataRoot 'dev.slimevr.SlimeVR'
$isoElectronDir = Join-Path $isoSlimeDir 'electron'
New-Item -ItemType Directory -Force -Path $isoElectronDir | Out-Null

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$isoVrConfig = Join-Path $isoSlimeDir 'vrconfig.yml'
if (-not (Test-Path $isoVrConfig)) {
    $realVrConfig = Join-Path $realSlimeDir 'vrconfig.yml'
    if (Test-Path $realVrConfig) {
        $raw = [System.IO.File]::ReadAllText($realVrConfig, [System.Text.Encoding]::UTF8)
        [System.IO.File]::WriteAllText((Join-Path $isoSlimeDir 'vrconfig.stock_snapshot.yml'), $raw, $utf8NoBom)
        $patched = Convert-VrConfigCleanPortable $raw
        [System.IO.File]::WriteAllText($isoVrConfig, $patched, $utf8NoBom)
        Write-Host "Migrated trackers, skeleton proportions, and tap triggers locally with clean SHARK defaults."
    } else {
        $minimal = "---`r`nfilters:`r`n  type: `"none`"`r`n  amount: 0.0`r`ntapDetection:`r`n  yawResetDelay: 2.0`r`nmodelVersion: `"15`"`r`n"
        [System.IO.File]::WriteAllText($isoVrConfig, $minimal, $utf8NoBom)
        Write-Host "Created fresh local vrconfig.yml with clean SHARK defaults."
    }
}

$isoGuiSettings = Join-Path $isoSlimeDir 'gui-settings.dat'
if (-not (Test-Path $isoGuiSettings)) {
    $realGuiSettings = Join-Path $realSlimeDir 'gui-settings.dat'
    if (Test-Path $realGuiSettings) {
        Copy-Item -Path $realGuiSettings -Destination $isoGuiSettings -Force
    } else {
        [System.IO.File]::WriteAllText($isoGuiSettings, "{`n  `"doneOnboarding`": true`n}`n", $utf8NoBom)
    }
}

$isoIkConfig = Join-Path $isoSlimeDir 'ik_heading_config.yml'
if (-not (Test-Path $isoIkConfig)) {
    $realIkConfig = Join-Path $realSlimeDir 'ik_heading_config.yml'
    if (Test-Path $realIkConfig) {
        $rawIk = [System.IO.File]::ReadAllText($realIkConfig, [System.Text.Encoding]::UTF8)
        [System.IO.File]::WriteAllText((Join-Path $isoSlimeDir 'ik_heading_config.stock_snapshot.yml'), $rawIk, $utf8NoBom)
        $patchedIk = Convert-IkHeadingConfigPortable $rawIk
        [System.IO.File]::WriteAllText($isoIkConfig, $patchedIk, $utf8NoBom)
        Write-Host "Cloned ik_heading_config.yml locally with poseDisagreementGuardEnabled = false."
    }
}

# 6. Launch EV-signed runtime\slimevr.exe detached from console with isolated AppData and custom slimevr.jar
Remove-Item Env:_JAVA_OPTIONS -ErrorAction SilentlyContinue
Remove-Item Env:JAVA_TOOL_OPTIONS -ErrorAction SilentlyContinue
$env:JAVA_HOME = Join-Path $stockDir 'jre'
$env:SLIMEVR_PORTABLE_APPDATA = $isoDataRoot
$env:APPDATA = $isoDataRoot
if (-not $env:SLIMEVR_RECORDER_DIR -or [string]::IsNullOrWhiteSpace($env:SLIMEVR_RECORDER_DIR)) {
    $env:SLIMEVR_RECORDER_DIR = Join-Path $PortableRoot 'recordings'
}
$env:PATH = "$runtimeDir;" + $env:PATH

$slimeExe = Join-Path $runtimeDir 'slimevr.exe'
$argStr = "_ `"--user-data-dir=$isoElectronDir`" --path `"$PortableRoot`""
Write-Host "Launching Portable SlimeVR..."
$proc = Start-Process -FilePath $slimeExe -ArgumentList $argStr -WorkingDirectory $PortableRoot -PassThru
Start-Sleep -Milliseconds 1200
if ($proc.HasExited) {
    Fail-Friendly "SlimeVR exited immediately with code $($proc.ExitCode)."
}
exit 0
