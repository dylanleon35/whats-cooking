@echo off
rem Double-click to set up the project on Windows. See setup.ps1.
rem Started from PowerShell 7, Windows PowerShell would inherit PowerShell 7's
rem module path and fail to load its own modules; clearing it restores the default.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set SETUP_EXIT=%ERRORLEVEL%
echo.
pause
exit /b %SETUP_EXIT%
