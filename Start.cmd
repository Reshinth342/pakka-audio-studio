@echo off
setlocal
cd /d "%~dp0" || exit /b 1
where ffmpeg >nul 2>&1 || goto :media
where ffprobe >nul 2>&1 || goto :media
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || goto :failed
)
fc /b requirements.txt .venv\installed.txt >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
  copy /y requirements.txt .venv\installed.txt >nul
)
echo Open http://127.0.0.1:8050/ when the server is ready.
".venv\Scripts\python.exe" run.py
if errorlevel 1 goto :failed
exit /b 0
:media
echo Install FFmpeg and ffprobe on PATH, then restart.
pause
exit /b 1
:failed
echo Check Python 3.11, network access and the error above.
pause
exit /b 1
