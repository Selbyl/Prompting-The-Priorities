@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PY=%LOCALAPPDATA%\PTP-Models\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Set up the CUDA environment as described in README.md.
    pause
    exit /b 1
)
echo Loading archived prompts and starting the CUDA pilot.
"%PY%" -u time_4090.py %* 2>"4090-last-run.log"
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" type "4090-last-run.log"
pause
exit /b %RESULT%
