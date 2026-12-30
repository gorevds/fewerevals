@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python start.py ui
) else (
  py -3 start.py ui
)
if errorlevel 1 pause
