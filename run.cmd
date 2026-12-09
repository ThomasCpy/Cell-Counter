@echo off
rem Starts Cell Counter from source; the first start sets up runtime\ (network needed)
setlocal
cd /d "%~dp0"
if exist "runtime\venv\Scripts\python.exe" goto ui
echo First start: setup of runtime\. This takes several minutes.
set "BOOT=python"
where py >nul 2>nul
if not errorlevel 1 set "BOOT=py -3"
%BOOT% tools\bootstrap.py
if errorlevel 1 goto fail
:ui
if exist "frontend\dist\index.html" goto start
"runtime\venv\Scripts\python.exe" tools\bootstrap.py --ui
if errorlevel 1 goto fail
:start
start "" "runtime\venv\Scripts\pythonw.exe" app.py
exit /b 0
:fail
echo Setup failed. See the messages above.
pause
exit /b 1
