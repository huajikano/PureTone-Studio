@echo off
setlocal
cd /d "%~dp0"
where pythonw.exe >nul 2>nul
if %ERRORLEVEL%==0 (
    start "" pythonw.exe "main.py"
    exit /b 0
)
where python.exe >nul 2>nul
if %ERRORLEVEL%==0 (
    start "" python.exe "main.py"
    exit /b 0
)
echo Python was not found in PATH.
pause
exit /b 1
