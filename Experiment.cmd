@echo off
setlocal
wsl.exe -d Ubuntu-24.04 --cd "%~dp0." --exec /bin/bash scripts/experiment.sh %*
set "result=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %result%
