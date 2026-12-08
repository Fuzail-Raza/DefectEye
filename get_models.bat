@echo off
rem Downloads the trained models (about 2.1 GB) from GitHub (branch models) and copies them into ui\. Run once.
setlocal
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "ui\.venv_demo\Scripts\python.exe" set "PY=ui\.venv_demo\Scripts\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py -3.12" || set "PY=python")
%PY% get_models.py
pause
