@echo off
cd /d "%~dp0"
set "PY=D:\Abhay\svgrn-env\Scripts\python.exe"
"%PY%" -c "import pygam" 2>nul
if errorlevel 1 "%PY%" -m pip install "pygam==0.11.0"
if errorlevel 1 exit /b 1
"%PY%" -u plot_combined_tf_weights.py --top 3 --pdf
