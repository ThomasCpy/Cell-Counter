@echo off
rem Builds dist\Cell Counter\Cell Counter.exe and the desktop shortcut
setlocal
cd /d "%~dp0"
if exist "runtime\venv\Scripts\python.exe" goto build
echo Runtime not set up. Start run.cmd once first.
pause
exit /b 1
:build
"runtime\venv\Scripts\python.exe" tools\build_exe.py %*
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Build failed. See the messages above.
pause
exit /b 1
