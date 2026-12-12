@echo off
setlocal
set "PORTABLE_DIR=%~dp0"
if "%PORTABLE_DIR:~-1%"=="\" set "PORTABLE_DIR=%PORTABLE_DIR:~0,-1%"
set "SLIMEVR_RECORDER_DIR=%PORTABLE_DIR%\recordings"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%PORTABLE_DIR%\resources\launch_beta.ps1" -PortableRoot "%PORTABLE_DIR%"
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)
endlocal
exit /b 0
