@echo off
cd /d "%~dp0"
echo Starting ElimuSentry at http://127.0.0.1:8765
echo Open that address in your browser. Press Ctrl+C here to stop.
".venv\Scripts\python.exe" -m src.dashboard
pause
