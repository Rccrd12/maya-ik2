@echo off
rem Mantissa for Windows (Mantissa-Setup.exe installs this as START-MANTISSA.bat, and the Start menu's "Mantissa" runs it).
rem The first start checks the PC, finds the model on it or downloads it after asking, and builds its index; every
rem start then loads the model and opens the page in the browser. Closing this window stops Mantissa.
rem START-MANTISSA.bat --help lists the options (--setup, --check, --bench, --report, --port ...).
setlocal
title Mantissa
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo.
  echo  python\python.exe is missing: install Mantissa again with Mantissa-Setup.exe.
  echo.
  pause
  exit /b 1
)
rem the engine's CUDA libraries (cuBLAS) are in build\: the engine and the vision encoder find them there
set "PATH=%~dp0build;%PATH%"
"python\python.exe" mantissa_app.py %*
if errorlevel 1 pause
exit /b
