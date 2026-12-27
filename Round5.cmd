@echo off
setlocal
wsl.exe -d Ubuntu-24.04 --cd "%~dp0." --exec /bin/bash scripts/round5.sh
set "result=%ERRORLEVEL%"
pause
exit /b %result%
