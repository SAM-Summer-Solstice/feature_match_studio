@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
title Feature Detection and Matching Workbench

echo ============================================================
echo   Feature Detection and Matching Workbench (SIFT / ORB / AKAZE)
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found.
    echo         Install Python 3.10+ from https://www.python.org/downloads/
    echo         and check "Add python.exe to PATH" during installation.
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYVER=%%v
echo [INFO] Python %PYVER% detected.

rem ---- Arguments: [port] [--gpu] [--deep] ----
rem   --gpu   install optional GPU deps (CUDA PyTorch + LightGlue, ~2.7 GB)
rem   --deep  enable SuperPoint + LightGlue matching (GPU preferred)
set PORT=8000
set USE_GPU=%FMS_GPU%
if "%USE_GPU%"=="" set USE_GPU=0
set USE_DEEP=0
for %%a in (%*) do (
    if /i "%%a"=="--gpu" (
        set USE_GPU=1
    ) else if /i "%%a"=="--deep" (
        set USE_DEEP=1
    ) else (
        set PORT=%%a
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating virtual environment .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment .venv already exists.
)

echo [2/4] Installing core dependencies ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [WARN] Default index failed, retrying with Tsinghua mirror ...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed. Please check your network.
        pause
        exit /b 1
    )
)

if "%USE_GPU%"=="1" (
    echo [3/4] Installing optional GPU dependencies - CUDA PyTorch plus LightGlue ...
    echo       First install downloads about 2.7 GB, please wait.
    ".venv\Scripts\python.exe" -m pip install -r requirements-gpu.txt
    if errorlevel 1 (
        echo [WARN] GPU dependency installation failed. Continue in CPU mode.
    )
) else (
    echo [3/4] Skipping GPU dependencies. Add --gpu or set FMS_GPU=1 to install.
)

rem ---- Verify that PyTorch is really a CUDA build with a visible GPU ----
rem PyPI ships a CPU-only torch wheel by default, so this check is essential.
rem Results are written to a temp file to avoid quoting pitfalls with for /f.
set GPU_FILE=%TEMP%\fms_gpu_check.txt
set CUDA_OK=0
set TORCH_INFO=torch not installed

del "%GPU_FILE%" >nul 2>nul
".venv\Scripts\python.exe" -c "import torch;print(1 if torch.cuda.is_available() else 0)" > "%GPU_FILE%" 2>nul
if exist "%GPU_FILE%" set /p CUDA_OK=<"%GPU_FILE%"

del "%GPU_FILE%" >nul 2>nul
".venv\Scripts\python.exe" -c "import torch;print(str(torch.__version__)+' cuda_build='+str(torch.version.cuda))" > "%GPU_FILE%" 2>nul
if exist "%GPU_FILE%" set /p TORCH_INFO=<"%GPU_FILE%"
del "%GPU_FILE%" >nul 2>nul

echo [INFO] PyTorch: !TORCH_INFO!
if "%CUDA_OK%"=="1" (
    echo [INFO] CUDA is available. GPU deep matching is ready - use --deep to enable.
) else (
    echo [INFO] No usable CUDA device, classical CPU methods will be used.
    if "%USE_GPU%"=="1" (
        echo [TIP] cuda_build=None means a CPU-only PyTorch wheel is installed.
        echo [TIP] Reinstall with: .venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
        echo [TIP] Check the driver with: nvidia-smi
    )
)

echo [4/4] Starting server on port %PORT% ...
echo.
echo   Open in browser:  http://127.0.0.1:%PORT%
echo   API docs:         http://127.0.0.1:%PORT%/docs
echo   Press Ctrl+C to stop.
echo.
if "%USE_DEEP%"=="1" (
    ".venv\Scripts\python.exe" run.py --port %PORT% --deep
) else (
    ".venv\Scripts\python.exe" run.py --port %PORT%
)

echo.
echo Server stopped.
pause
