@echo off
setlocal EnableExtensions

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "SRC_DLL=%SCRIPT_DIR%\driver_slimevr.dll"
set "SHA_FILE=%SCRIPT_DIR%\driver_slimevr.dll.sha256"
set "MARKER_FILE=%SCRIPT_DIR%\installed_driver_path.txt"
set "EXPECTED_HASH=46172CDFD817E73CCBA91AF44F5957A9F7AC71941CC26833DE13D5431B3CBC14"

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

echo === SlimeVR SHARK Custom SteamVR Driver Installer ===
echo.

tasklist /FI "IMAGENAME eq vrserver.exe" 2>NUL | find /I "vrserver.exe" >NUL
if "%ERRORLEVEL%"=="0" goto :vrserver_running
goto :vrserver_ok

:vrserver_running
echo ERROR: vrserver.exe is still running.
echo Close SteamVR completely first, then run Install_Custom_Driver.cmd again.
goto :fail

:vrserver_ok
if exist "%SRC_DLL%" goto :src_ok
echo ERROR: Custom driver not found:
echo   "%SRC_DLL%"
goto :fail

:src_ok
set "FILE_HASH="
if not exist "%SHA_FILE%" goto :sha_file_done
set "_SLIME_SHA_FILE=%SHA_FILE%"
for /f "usebackq delims=" %%H in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; try{ $t=[System.IO.File]::ReadAllText($env:_SLIME_SHA_FILE); foreach($ln in ($t -split '\r?\n')){ $s=$ln.Trim(); if($s -ne ''){ $tok=($s -split '\s+')[0]; if($tok -match '^[0-9A-Fa-f]{64}$'){ [Console]::Out.WriteLine($tok.ToUpperInvariant()); exit 0 }; exit 1 } }; exit 1 }catch{ exit 1 }"`) do if not defined FILE_HASH set "FILE_HASH=%%H"
set "_SLIME_SHA_FILE="
if not defined FILE_HASH goto :sha_file_invalid
set "EXPECTED_HASH=%FILE_HASH%"
goto :sha_file_done

:sha_file_invalid
echo ERROR: Invalid or empty checksum file:
echo   "%SHA_FILE%"
goto :fail

:sha_file_done
set "_SLIME_HASH_FILE=%SRC_DLL%"
call :sha256 SRC_HASH
if errorlevel 1 goto :src_hash_err
if not defined SRC_HASH goto :src_hash_err
if /I "%SRC_HASH%"=="%EXPECTED_HASH%" goto :src_hash_ok
echo ERROR: Bundled custom driver SHA-256 mismatch!
echo   Expected: %EXPECTED_HASH%
echo   Actual  : %SRC_HASH%
goto :fail

:src_hash_err
echo ERROR: Failed to compute SHA-256 of bundled custom driver_slimevr.dll.
goto :fail

:src_hash_ok
set "TARGET_DIR="
set "_SLIME_EXPLICIT=%EXPLICIT_ARG%"
call :find_target
if defined TARGET_DIR goto :target_found

if defined EXPLICIT_ARG goto :explicit_not_found
if "%NO_PAUSE%"=="1" goto :auto_not_found

echo Could not auto-locate driver_slimevr.dll.
echo Paste the folder path containing driver_slimevr.dll (or SteamVR/driver root),
echo or press Enter to cancel:
set "_SLIME_EXPLICIT="
set /p "_SLIME_EXPLICIT=> "
if not defined _SLIME_EXPLICIT goto :user_cancelled
call :find_target
if defined TARGET_DIR goto :target_found
echo ERROR: driver_slimevr.dll was not found under the entered folder path.
goto :fail

:user_cancelled
echo Cancelled.
goto :fail

:explicit_not_found
echo ERROR: driver_slimevr.dll was not found under specified path:
echo   "%EXPLICIT_ARG%"
echo Pass either the win64 folder containing driver_slimevr.dll or the slimevr driver root folder.
goto :fail

:auto_not_found
echo ERROR: Could not auto-locate SteamVR SlimeVR driver (driver_slimevr.dll).
echo Install the stock SlimeVR SteamVR driver first, or pass the driver folder path as argument 1.
goto :fail

:target_found
set "TARGET_DLL=%TARGET_DIR%\driver_slimevr.dll"
set "BACKUP_DLL=%TARGET_DIR%\driver_slimevr.dll.stock_backup"
set "BACKUP_TMP=%TARGET_DIR%\driver_slimevr.dll.stock_backup.tmp"

if exist "%TARGET_DLL%" goto :target_dll_ok
echo ERROR: Target driver_slimevr.dll not found:
echo   "%TARGET_DLL%"
goto :fail

:target_dll_ok
set "_SLIME_HASH_FILE=%TARGET_DLL%"
call :sha256 CUR_HASH
if errorlevel 1 goto :cur_hash_err
if not defined CUR_HASH goto :cur_hash_err
goto :cur_hash_ok

:cur_hash_err
echo ERROR: Failed to compute SHA-256 of existing target driver_slimevr.dll.
goto :fail

:cur_hash_ok
if exist "%BACKUP_DLL%" goto :backup_exists
if /I "%CUR_HASH%"=="%SRC_HASH%" goto :already_custom_no_backup

echo Creating single verified stock backup:
echo   "%BACKUP_DLL%"
if exist "%BACKUP_TMP%" del /F /Q "%BACKUP_TMP%" >NUL 2>&1
copy /Y "%TARGET_DLL%" "%BACKUP_TMP%" >NUL
if errorlevel 1 goto :backup_copy_err
set "_SLIME_HASH_FILE=%BACKUP_TMP%"
call :sha256 BAK_HASH
if errorlevel 1 goto :backup_verify_err
if not defined BAK_HASH goto :backup_verify_err
if /I not "%BAK_HASH%"=="%CUR_HASH%" goto :backup_verify_err
move /Y "%BACKUP_TMP%" "%BACKUP_DLL%" >NUL
if errorlevel 1 goto :backup_move_err
echo Stock backup SHA-256: %BAK_HASH%
goto :do_copy

:backup_copy_err
if exist "%BACKUP_TMP%" del /F /Q "%BACKUP_TMP%" >NUL 2>&1
echo ERROR: Failed to create stock backup. Ensure SteamVR is closed and try running as Administrator.
goto :fail

:backup_verify_err
if exist "%BACKUP_TMP%" del /F /Q "%BACKUP_TMP%" >NUL 2>&1
echo ERROR: Stock backup SHA-256 verification failed. Aborting before modifying target DLL.
goto :fail

:backup_move_err
if exist "%BACKUP_TMP%" del /F /Q "%BACKUP_TMP%" >NUL 2>&1
echo ERROR: Failed to finalize atomic stock backup rename. Aborting before modifying target DLL.
goto :fail

:backup_exists
echo Stock backup already exists (preserving original):
echo   "%BACKUP_DLL%"
goto :do_copy

:already_custom_no_backup
echo WARNING: Target driver_slimevr.dll is already this custom driver and no stock backup exists.
echo Skipping backup creation so the custom DLL is not saved as stock.
goto :do_copy

:do_copy
echo Installing custom driver_slimevr.dll to:
echo   "%TARGET_DLL%"
copy /Y "%SRC_DLL%" "%TARGET_DLL%" >NUL
if errorlevel 1 goto :install_copy_err

set "_SLIME_HASH_FILE=%TARGET_DLL%"
call :sha256 DST_HASH
if errorlevel 1 goto :install_verify_err
if not defined DST_HASH goto :install_verify_err
if /I not "%DST_HASH%"=="%SRC_HASH%" goto :install_verify_err

set "_SLIME_MARKER=%MARKER_FILE%"
set "_SLIME_TARGET_DIR=%TARGET_DIR%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "[System.IO.File]::WriteAllText($env:_SLIME_MARKER, $env:_SLIME_TARGET_DIR + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))" >NUL 2>&1
if errorlevel 1 echo WARNING: Could not write installed_driver_path.txt next to script.
set "_SLIME_MARKER="
set "_SLIME_TARGET_DIR="

echo.
echo SUCCESS: Custom driver_slimevr.dll installed and verified.
echo   Target : "%TARGET_DLL%"
echo   SHA-256: %DST_HASH%
if exist "%BACKUP_DLL%" echo   Backup : "%BACKUP_DLL%"
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 0

:install_copy_err
echo ERROR: Failed to copy custom driver_slimevr.dll. Ensure SteamVR is closed and try running as Administrator.
goto :fail

:install_verify_err
echo ERROR: Installed driver SHA-256 verification FAILED!
echo   Expected: %SRC_HASH%
echo   Actual  : %DST_HASH%
goto :fail

:fail
echo.
if "%NO_PAUSE%"=="0" pause
exit /b 1

:find_target
set "TARGET_DIR="
set "_SLIME_FILE=driver_slimevr.dll"
set "_SLIME_MARKER="
for /f "usebackq delims=" %%R in (`powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='SilentlyContinue'; $fn=$env:_SLIME_FILE; function Find-InRoot([string]$r){ if([string]::IsNullOrWhiteSpace($r)){return $null}; $r=$r.Trim().Trim([char]34).TrimEnd('\','/'); if([string]::IsNullOrWhiteSpace($r)){return $null}; if((Test-Path -LiteralPath $r -PathType Leaf) -and ([System.IO.Path]::GetFileName($r) -ieq $fn)){return [System.IO.Path]::GetDirectoryName($r)}; foreach($s in @('','bin\win64','drivers\slimevr\bin\win64','slimevr\bin\win64','driver\slimevr\bin\win64')){ $d=if($s -eq ''){$r}else{Join-Path $r $s}; if(Test-Path -LiteralPath (Join-Path $d $fn) -PathType Leaf){return $d} }; return $null }; if(-not [string]::IsNullOrWhiteSpace($env:_SLIME_EXPLICIT)){ $h=Find-InRoot $env:_SLIME_EXPLICIT; if($h){[Console]::Out.WriteLine($h)}; exit 0 }; $vp=Join-Path $env:LOCALAPPDATA 'openvr\openvrpaths.vrpath'; if(Test-Path -LiteralPath $vp -PathType Leaf){ try{ $j=ConvertFrom-Json ([System.IO.File]::ReadAllText($vp)); foreach($d in @($j.external_drivers)){ if($null -ne $d){ $h=Find-InRoot ([string]$d); if($h){[Console]::Out.WriteLine($h); exit 0} } }; foreach($rt in @($j.runtime)){ if($null -ne $rt){ $h=Find-InRoot ([string]$rt); if($h){[Console]::Out.WriteLine($h); exit 0} } } }catch{} }; $libs=New-Object System.Collections.Generic.List[string]; $sk=Get-ItemProperty 'HKCU:\Software\Valve\Steam'; if($sk -and $sk.SteamPath){ $sm=($sk.SteamPath -replace '/','\').TrimEnd('\'); [void]$libs.Add($sm); $vdf=Join-Path $sm 'steamapps\libraryfolders.vdf'; if(Test-Path -LiteralPath $vdf -PathType Leaf){ $vt=[System.IO.File]::ReadAllText($vdf); foreach($m in [regex]::Matches($vt,'\x22path\x22\s+\x22([^\x22]+)\x22')){ $lb=($m.Groups[1].Value -replace '\\\\','\').TrimEnd('\'); if(-not $libs.Contains($lb)){[void]$libs.Add($lb)} } } }; foreach($lb in $libs){ $h=Find-InRoot (Join-Path $lb 'steamapps\common\SteamVR'); if($h){[Console]::Out.WriteLine($h); exit 0}; $sd=Join-Path $lb 'steamapps\common\SlimeVR'; if(Test-Path -LiteralPath $sd -PathType Container){ $h=Find-InRoot $sd; if($h){[Console]::Out.WriteLine($h); exit 0}; foreach($f in (Get-ChildItem -LiteralPath $sd -Filter $fn -Recurse -Depth 4 -File)){ [Console]::Out.WriteLine($f.DirectoryName); exit 0 } } }; $h=Find-InRoot 'C:\Program Files (x86)\Steam\steamapps\common\SteamVR\drivers\slimevr\bin\win64'; if($h){[Console]::Out.WriteLine($h); exit 0}"`) do if not defined TARGET_DIR set "TARGET_DIR=%%R"
set "_SLIME_FILE="
set "_SLIME_EXPLICIT="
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
