@echo off
rem One-time setup on a laptop that has no project .venv. Needs Python 3.12 (python.org) and internet ONCE for pip.
rem Creates ui\.venv_demo with what the demo needs (no CUDA, no PyTorch). Afterwards the demo runs offline: ui\run_demo.bat
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set "PYLAUNCH=py -3.12") || (set "PYLAUNCH=python")
%PYLAUNCH% -m venv .venv_demo
if errorlevel 1 (
  echo Could not create the environment. Install Python 3.12 from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
.venv_demo\Scripts\python.exe -m pip install --upgrade pip
.venv_demo\Scripts\python.exe -m pip install -r requirements_ui.txt
if errorlevel 1 (
  echo.
  echo pip failed. Check the internet connection and free disk space, then run this file again.
  pause
  exit /b 1
)
echo.
echo Done. Optional, for the defect-type prediction (about 250 MB download):
echo   .venv_demo\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
echo Start the demo with ui\run_demo.bat
pause
