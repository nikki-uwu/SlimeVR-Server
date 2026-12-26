@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "MARKER_FILE=%SCRIPT_DIR%\installed_driver_path.txt"

set "NO_PAUSE=0"
set "EXPLICIT_ARG="
:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--no-pause" goto :arg_no_pause
if not defined EXPLICIT_ARG set "EXPLICIT_ARG=%~1"
shift
goto :parse_args
:arg_no_pause
set "NO_PAUSE=1"
shift
goto :parse_args
:args_done

echo === SlimeVR Original SteamVR Driver Restore ===
echo.

tasklist /FI "IMAGENAME eq vrserver.exe" 2>NUL | find /I "vrserver.exe" >NUL
if "%ERRORLEVEL%"=="0" goto :vrserver_running
goto :vrserver_ok

:vrserver_running
echo ERROR: vrserver.exe is still running.
echo Close SteamVR completely first, then run Restore_Original_Driver.cmd again.
goto :fail

:vrserver_ok
set "TARGET_DIR="
set "_SLIME_EXPLICIT=%EXPLICIT_ARG%"
call :find_backup
if defined TARGET_DIR goto :backup_found

if defined EXPLICIT_ARG goto :explicit_not_found
if "%NO_PAUSE%"=="1" goto :auto_not_found

echo Could not auto-locate driver_slimevr.dll.stock_backup.
echo Paste the folder path containing driver_slimevr.dll.stock_backup (or driver root),
echo or press Enter to cancel:
set "_SLIME_EXPLICIT="
set /p "_SLIME_EXPLICIT=> "
if not defined _SLIME_EXPLICIT goto :user_cancelled
call :find_backup
if defined TARGET_DIR goto :backup_found
echo ERROR: driver_slimevr.dll.stock_backup was not found under the entered folder path.
goto :fail

:user_cancelled
echo Cancelled.
goto :fail

:explicit_not_found
echo ERROR: driver_slimevr.dll.stock_backup was not found under specified path:
echo   "%EXPLICIT_ARG%"
goto :fail

:auto_not_found
echo ERROR: Stock backup (driver_slimevr.dll.stock_backup) was not found.
echo The original driver may already be restored, or pass the driver folder path as argument 1.
goto :fail

:backup_found
set "TARGET_DLL=%TARGET_DIR%\driver_slimevr.dll"
set "BACKUP_DLL=%TARGET_DIR%\driver_slimevr.dll.stock_backup"

if exist "%BACKUP_DLL%" goto :backup_ok
echo ERROR: Stock backup not found:
echo   "%BACKUP_DLL%"
goto :fail

:backup_ok
set "_SLIME_HASH_FILE=%BACKUP_DLL%"
call :sha256 BAK_HASH
if errorlevel 1 goto :bak_hash_err
if not defined BAK_HASH goto :bak_hash_err
goto :bak_hash_ok

:bak_hash_err
echo ERROR: Failed to compute SHA-256 of stock backup.
goto :fail

:bak_hash_ok
echo Restoring original stock driver_slimevr.dll from:
echo   "%BACKUP_DLL%"
copy /Y "%BACKUP_DLL%" "%TARGET_DLL%" >NUL
if errorlevel 1 goto :restore_copy_err

set "_SLIME_HASH_FILE=%TARGET_DLL%"
call :sha256 DST_HASH
if errorlevel 1 goto :restore_verify_err
if not defined DST_HASH goto :restore_verify_err
if /I not "%DST_HASH%"=="%BAK_HASH%" goto :restore_verify_err

del /F /Q "%BACKUP_DLL%" >NUL 2>&1
if exist "%MARKER_FILE%" del /F /Q "%MARKER_FILE%" >NUL 2>&1

echo.
echo SUCCESS: Original stock driver_slimevr.dll restored and verified.
echo   Target : "%TARGET_DLL%"
echo   SHA-256: %DST_HASH%
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 0

:restore_copy_err
echo ERROR: Failed to restore original driver_slimevr.dll. Ensure SteamVR is closed and try running as Administrator.
goto :fail

:restore_verify_err
echo ERROR: Restored driver SHA-256 verification FAILED! Stock backup was kept intact.
echo   Expected: %BAK_HASH%
echo   Actual  : %DST_HASH%
goto :fail

:fail
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:find_backup
set "TARGET_DIR="
set "_SLIME_FILE=driver_slimevr.dll.stock_backup"
set "_SLIME_MARKER=%MARKER_FILE%"
for /f "usebackq delims=" %%R in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='SilentlyContinue'; $fn=$env:_SLIME_FILE; function Find-InRoot([string]$r){ if([string]::IsNullOrWhiteSpace($r)){return $null}; $r=$r.Trim().Trim([char]34).TrimEnd('\','/'); if([string]::IsNullOrWhiteSpace($r)){return $null}; if((Test-Path -LiteralPath $r -PathType Leaf) -and ([System.IO.Path]::GetFileName($r) -ieq $fn)){return [System.IO.Path]::GetDirectoryName($r)}; foreach($s in @('','bin\win64','drivers\slimevr\bin\win64','slimevr\bin\win64','driver\slimevr\bin\win64')){ $d=if($s -eq ''){$r}else{Join-Path $r $s}; if(Test-Path -LiteralPath (Join-Path $d $fn) -PathType Leaf){return $d} }; return $null }; if(-not [string]::IsNullOrWhiteSpace($env:_SLIME_EXPLICIT)){ $h=Find-InRoot $env:_SLIME_EXPLICIT; if($h){[Console]::Out.WriteLine($h)}; exit 0 }; if(-not [string]::IsNullOrWhiteSpace($env:_SLIME_MARKER) -and (Test-Path -LiteralPath $env:_SLIME_MARKER -PathType Leaf)){ $ml=[System.IO.File]::ReadAllText($env:_SLIME_MARKER).Split([char]10)[0].Trim(); $h=Find-InRoot $ml; if($h){[Console]::Out.WriteLine($h); exit 0} }; $vp=Join-Path $env:LOCALAPPDATA 'openvr\openvrpaths.vrpath'; if(Test-Path -LiteralPath $vp -PathType Leaf){ try{ $j=ConvertFrom-Json ([System.IO.File]::ReadAllText($vp)); foreach($d in @($j.external_drivers)){ if($null -ne $d){ $h=Find-InRoot ([string]$d); if($h){[Console]::Out.WriteLine($h); exit 0} } }; foreach($rt in @($j.runtime)){ if($null -ne $rt){ $h=Find-InRoot ([string]$rt); if($h){[Console]::Out.WriteLine($h); exit 0} } } }catch{} }; $libs=New-Object System.Collections.Generic.List[string]; $sk=Get-ItemProperty 'HKCU:\Software\Valve\Steam'; if($sk -and $sk.SteamPath){ $sm=($sk.SteamPath -replace '/','\').TrimEnd('\'); [void]$libs.Add($sm); $vdf=Join-Path $sm 'steamapps\libraryfolders.vdf'; if(Test-Path -LiteralPath $vdf -PathType Leaf){ $vt=[System.IO.File]::ReadAllText($vdf); foreach($m in [regex]::Matches($vt,'\x22path\x22\s+\x22([^\x22]+)\x22')){ $lb=($m.Groups[1].Value -replace '\\\\','\').TrimEnd('\'); if(-not $libs.Contains($lb)){[void]$libs.Add($lb)} } } }; foreach($lb in $libs){ $h=Find-InRoot (Join-Path $lb 'steamapps\common\SteamVR'); if($h){[Console]::Out.WriteLine($h); exit 0}; $sd=Join-Path $lb 'steamapps\common\SlimeVR'; if(Test-Path -LiteralPath $sd -PathType Container){ $h=Find-InRoot $sd; if($h){[Console]::Out.WriteLine($h); exit 0}; foreach($f in (Get-ChildItem -LiteralPath $sd -Filter $fn -Recurse -Depth 4 -File)){ [Console]::Out.WriteLine($f.DirectoryName); exit 0 } } }; $h=Find-InRoot 'C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\slimevr\bin\win64'; if($h){[Console]::Out.WriteLine($h); exit 0}"`) do if not defined TARGET_DIR set "TARGET_DIR=%%R"
set "_SLIME_FILE="
set "_SLIME_EXPLICIT="
set "_SLIME_MARKER="
exit /b 0

:sha256
set "_SLIME_OUT_VAR=%~1"
if not "%~2"=="" set "_SLIME_HASH_FILE=%~1"
if not "%~2"=="" set "_SLIME_OUT_VAR=%~2"
set "%_SLIME_OUT_VAR%="
set "_SLIME_HASH_VAL="
for /f "usebackq delims=" %%H in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; try{ $p=$env:_SLIME_HASH_FILE; if([string]::IsNullOrWhiteSpace($p) -or -not [System.IO.File]::Exists($p)){exit 1}; $fs=[System.IO.File]::OpenRead($p); try{ $sha=[System.Security.Cryptography.SHA256]::Create(); try{ $h=[System.BitConverter]::ToString($sha.ComputeHash($fs)).Replace('-','').ToUpperInvariant() }finally{ $sha.Dispose() } }finally{ $fs.Dispose() }; if($h -match '^[0-9A-Fa-f]{64}$'){[Console]::Out.WriteLine($h); exit 0}; exit 1 }catch{ exit 1 }"`) do if not defined _SLIME_HASH_VAL set "_SLIME_HASH_VAL=%%H"
set "_SLIME_HASH_FILE="
if not defined _SLIME_HASH_VAL goto :sha256_fail
set "%_SLIME_OUT_VAR%=%_SLIME_HASH_VAL%"
set "_SLIME_HASH_VAL="
set "_SLIME_OUT_VAR="
exit /b 0
:sha256_fail
set "_SLIME_OUT_VAR="
exit /b 1
