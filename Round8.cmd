@echo off
setlocal
cd /d "%~dp0"
python -B -m rollout_bench.reproduce8 %*
set "code=%ERRORLEVEL%"
pause
exit /b %code%
