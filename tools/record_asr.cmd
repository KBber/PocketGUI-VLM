@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv - see docs\asr_recording.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 tools\record_asr.py
set rc=%errorlevel%
pause
exit /b %rc%
