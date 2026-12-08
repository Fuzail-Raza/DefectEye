@echo off
rem DefectEye live demo. Double-click this file. It uses the project .venv if it exists, otherwise ui\.venv_demo (made by setup_demo.bat).
setlocal
cd /d "%~dp0.."
set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0.venv_demo\Scripts\python.exe"
if not exist "%PY%" (
  echo No Python environment found. Run ui\setup_demo.bat once, then start this file again.
  pause
  exit /b 1
)
if not exist "%~dp0models" if not exist "%~dp0..\cache\onnx" (
  echo The ONNX models are missing. Run ui\fetch_models.bat once, then start this file again.
  pause
  exit /b 1
)
rem The demo never needs the GPU.
set CUDA_VISIBLE_DEVICES=-1
echo Starting DefectEye... keep this window open during the demo. Close it to stop.
"%PY%" -m ui.app %*
if errorlevel 1 (
  echo.
  echo The server stopped with an error. If the port is busy, start with:  ui\run_demo.bat --port 8001
  pause
)
