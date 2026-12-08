@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=D:\Abhay\svgrn-env\Scripts\python.exe"
set "TEMP=D:\AHSVGRN\tmp\spaceexpress"
set "TMP=%TEMP%"
set "MPLCONFIGDIR=%TEMP%\matplotlib"
set "PYTHONDONTWRITEBYTECODE=1"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=2"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%PYTHON%" (
 echo Python environment missing: %PYTHON%
 exit /b 1
)
echo Starting or resuming shared f2/s18 coordinates. Existing SVGRN results stay unchanged.
"%PYTHON%" -u run_spaceexpress_alignment.py --device cuda:0 --hvg-input linear %*
if errorlevel 1 (
 echo Run stopped. Read results\spaceexpress_f2_s18\shared_alignment\training.log
 echo Repeat this command after fixing the reported issue to resume the saved checkpoint.
 exit /b 1
)
echo Embedding complete. Review alignment_QC.png and embedding_overlay.png before subtracting weights.
echo Instructions: RUN_SHARED_ALIGNMENT.md
endlocal
