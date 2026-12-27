@echo off
rem Starts the NDM demo and opens the page. Keep this window open. Press Ctrl+C to stop.
cd /d "%~dp0"
echo Starting NDM demo ... the browser will open in a few seconds.
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"
python -m app.app
pause
