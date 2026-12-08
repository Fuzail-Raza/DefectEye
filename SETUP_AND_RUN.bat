@echo off
rem DefectEye: one-click setup and start on Windows. Needs Python 3.12 (python.org, tick "Add python.exe to PATH") and internet the first time.
setlocal
cd /d "%~dp0"
if not exist "ui\.venv_demo\Scripts\python.exe" if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating the Python environment ...
  pushd ui
  where py >nul 2>nul && (py -3.12 -m venv .venv_demo) || (python -m venv .venv_demo)
  if errorlevel 1 ( echo Could not create the environment. Install Python 3.12 from python.org. & popd & pause & exit /b 1 )
  .venv_demo\Scripts\python.exe -m pip install --upgrade pip
  .venv_demo\Scripts\python.exe -m pip install -r requirements_ui.txt
  echo Installing PyTorch CPU for the defect-type prediction ...
  .venv_demo\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
  popd
)
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0ui\.venv_demo\Scripts\python.exe"
if not exist "ui\models" (
  echo [2/3] Downloading the models, about 2.1 GB ...
  "%PY%" get_models.py
  if errorlevel 1 ( echo Model download failed. Check the internet connection and run this file again. & pause & exit /b 1 )
)
echo [3/3] Starting DefectEye ...
call ui\run_demo.bat
