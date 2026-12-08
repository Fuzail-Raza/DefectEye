@echo off
rem Copies the demo models (ONNX + type weights) into this ui folder from submission_demo_models or the project cache.
setlocal
cd /d "%~dp0.."
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv_demo\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m ui.tools.fetch_models %*
pause
