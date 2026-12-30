@echo off
setlocal
pushd "%~dp0.." || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing project virtual environment.
    pause
    exit /b 2
)
set "CARTESIA_API_KEY="
set "CARTESIA_VOICE_ID="
".venv\Scripts\python.exe" -I -B -X utf8 "tools\cartesia_windows.py"
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
popd
exit /b %rc%
