@echo off
setlocal
cd /d "%~dp0"
python -B -m rollout_bench.reproduce9 --full %*
set "code=%ERRORLEVEL%"
pause
exit /b %code%
