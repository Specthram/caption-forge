@echo off
REM Caption Forge - interactive installer (Windows).
REM Creates the virtual environment and installs everything needed. Use
REM run.bat afterwards to launch the app.

setlocal EnableExtensions EnableDelayedExpansion
title Caption Forge - Installer

echo ==========================================================
echo   Caption Forge - Installation
echo ==========================================================
echo.
echo This will create a local Python environment in .\venv and
echo install Caption Forge and its dependencies.
echo.
echo Requirements: Python 3.11-3.14 (3.12 recommended) and an NVIDIA GPU
echo with up-to-date drivers (CUDA 12.x).
echo.
echo ==========================================================
echo   Checking prerequisites
echo ==========================================================
echo.

REM --- Python check: pick a supported interpreter via the 'py' launcher ---
REM Preference order favours the most battle-tested build first. The chosen
REM version drives both the venv and the llama-cpp wheel ABI (cpXY), so it
REM must stay consistent across every 'py -!PYVER!' call below.
set "PYVER="
for %%p in (3.12 3.13 3.11 3.14) do (
    if not defined PYVER (
        py -%%p --version >nul 2>&1
        if !errorlevel! equ 0 set "PYVER=%%p"
    )
)
if not defined PYVER (
    echo ERROR: no supported Python found via the 'py' launcher.
    echo Install Python 3.11, 3.12, 3.13 or 3.14 (3.12 recommended) from
    echo https://www.python.org/downloads/ then run this installer again.
    echo.
    pause
    exit /b 1
)
for /f "delims=" %%v in ('py -!PYVER! --version') do echo Found %%v
echo.

REM --- Node.js / npm check (needed to build the React UI) ---
REM Non-fatal: the Python backend installs fine without it. Record SKIP_WEB
REM so the React build section below is skipped instead of failing late.
set "SKIP_WEB="
where node >nul 2>&1
if errorlevel 1 set "SKIP_WEB=1"
if not defined SKIP_WEB (
    where npm >nul 2>&1
    if errorlevel 1 set "SKIP_WEB=1"
)
if defined SKIP_WEB (
    echo WARNING: Node.js / npm not found on PATH.
    echo The Python backend will still be installed, but the React UI needs a
    echo build. Install Node.js 20+ from https://nodejs.org/ then run:
    echo     cd web ^&^& npm ci ^&^& npm run build
) else (
    for /f "delims=" %%v in ('node --version') do echo Found Node %%v
)
echo.

REM --- NVIDIA GPU check (the CUDA torch / llama-cpp builds need a driver) ---
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo WARNING: nvidia-smi not found - no NVIDIA driver detected.
    echo Caption Forge needs an NVIDIA GPU with CUDA 12.x drivers; the CUDA
    echo builds will not run on a CPU-only machine.
    set "GPUOK=N"
    set /p "GPUOK=Continue anyway? [y/N] (default N): "
    if /i not "!GPUOK!"=="y" (
        echo Aborting. Install NVIDIA drivers, then re-run this installer.
        echo.
        pause
        exit /b 1
    )
) else (
    echo Found NVIDIA driver:
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
)
echo.

REM --- GGUF support choice (asked first: it drives CUDA auto-detection) ---
echo GGUF support lets you caption with .gguf vision models (Qwen3-VL,
echo Gemma...). It installs llama-cpp-python (JamePeng CUDA build, ~330 MB).
echo Skip it if you only use .safetensors models.
set "GGUF=Y"
set /p "GG=Install GGUF support? [Y/n] (default Y): "
if /i "!GG!"=="n" set "GGUF=N"
set "LLVER="
if /i "!GGUF!"=="Y" (
    echo.
    echo Leave blank for the latest available build, or type a specific
    echo version such as 0.3.40.
    set /p "LLVER=llama-cpp version (blank = latest): "
)
echo.

REM --- CUDA build auto-detection ---
REM resolve_cuda.py reads the driver's CUDA ceiling from nvidia-smi and prints
REM the highest stable torch tag plus (with --gguf) the highest llama-cpp tag,
REM each capped at that ceiling. torch and llama-cpp are independent CUDA
REM builds, so their tags may differ. Falls back to a manual menu on failure.
set "GGFLAG="
if /i "!GGUF!"=="Y" set "GGFLAG=--gguf"
set "CUDA="
set "LCUDA="
for /f "usebackq tokens=1,2 delims= " %%a in (`py -!PYVER! tools\resolve_cuda.py !GGFLAG! 2^>nul`) do (
    set "CUDA=%%a"
    set "LCUDA=%%b"
)
REM Strip the leading 'cu' from the printed tags (cu130 -> 130).
if defined CUDA set "CUDA=!CUDA:cu=!"
if defined LCUDA set "LCUDA=!LCUDA:cu=!"

if defined CUDA (
    if /i "!GGUF!"=="Y" (
        echo Detected CUDA ceiling: torch cu!CUDA!, llama-cpp cu!LCUDA!.
    ) else (
        echo Detected CUDA ceiling: torch cu!CUDA!.
    )
    set "OVR="
    set /p "OVR=Press Enter to accept, or type another torch CUDA (e.g. 128): "
    if defined OVR set "CUDA=!OVR!"
) else (
    echo Could not auto-detect a CUDA build. Choose one manually:
    echo   [1] CUDA 12.8  (recommended - RTX 20/30/40/50 series)
    echo   [2] CUDA 12.6  (RTX 20/30/40 series)
    echo   [3] CUDA 12.4  (older drivers)
    echo.
    echo If unsure, choose 1. RTX 50-series (5080, 5090...) REQUIRES 12.8.
    set "CUDA=128"
    set /p "SEL=Enter choice [1-3] (default 1): "
    if "!SEL!"=="2" set "CUDA=126"
    if "!SEL!"=="3" set "CUDA=124"
)
REM llama-cpp falls back to the torch tag when its own tag is unknown.
if not defined LCUDA set "LCUDA=!CUDA!"
if "!LCUDA!"=="-" set "LCUDA=!CUDA!"
echo Using torch cu!CUDA!  /  llama-cpp cu!LCUDA!
echo.

REM --- Virtual environment ---
if not exist ".\venv\Scripts\activate.bat" (
    echo Creating virtual environment with Python !PYVER!...
    py -!PYVER! -m venv venv
    if !errorlevel! neq 0 (
        echo FAILED to create the virtual environment.
        pause
        exit /b 1
    )
)
call ".\venv\Scripts\activate.bat"

REM --- torch first, from the CUDA index ---
REM Must precede requirements.txt: transformers/accelerate/timm depend on
REM torch, so installing them first would pull the CPU build from PyPI and the
REM CUDA install would then be skipped as "already satisfied".
echo.
echo Installing torch / torchvision (cu!CUDA!)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu!CUDA!
if !errorlevel! neq 0 (
    echo FAILED to install torch.
    pause
    exit /b 1
)

REM --- Core dependencies ---
echo.
echo Installing dependencies from requirements.txt...
pip install -r requirements.txt
if !errorlevel! neq 0 (
    echo FAILED to install requirements.
    pause
    exit /b 1
)

REM --- GGUF support (optional) ---
if /i not "!GGUF!"=="Y" goto done

echo.
echo Resolving llama-cpp-python wheel for cu!LCUDA!...
set "WHL_URL="
set "WHL_SHA="
set "WHL_NAME="
for /f "usebackq tokens=1,2,3 delims= " %%a in (`py -!PYVER! tools\resolve_llama_wheel.py cu!LCUDA! "!LLVER!"`) do (
    set "WHL_URL=%%a"
    set "WHL_SHA=%%b"
    set "WHL_NAME=%%c"
)
if not defined WHL_URL (
    echo Could not find a matching llama-cpp wheel for cu!LCUDA! !LLVER!.
    echo Check your CUDA choice / version, or see the JamePeng releases:
    echo   https://github.com/JamePeng/llama-cpp-python/releases
    pause
    exit /b 1
)

if not exist "!WHL_NAME!" (
    echo Downloading !WHL_NAME! ...
    curl -L -o "!WHL_NAME!" "!WHL_URL!"
    if !errorlevel! neq 0 (
        echo FAILED to download the llama-cpp wheel.
        pause
        exit /b 1
    )
)

if not "!WHL_SHA!"=="-" (
    echo Verifying checksum...
    certutil -hashfile "!WHL_NAME!" SHA256 | findstr /i "!WHL_SHA!" >nul
    if !errorlevel! neq 0 (
        echo ERROR: checksum mismatch for !WHL_NAME! - deleting it.
        echo Re-run this installer to download it again.
        del "!WHL_NAME!"
        pause
        exit /b 1
    )
)

echo Installing !WHL_NAME! ...
pip install "!WHL_NAME!"
if !errorlevel! neq 0 (
    echo FAILED to install the llama-cpp wheel.
    pause
    exit /b 1
)

REM Remove the downloaded wheel now that it is installed (~330 MB freed).
del "!WHL_NAME!"

:done

REM --- React front-end (web/) ---
REM The new UI is a Vite + React app served by FastAPI. It needs Node.js to
REM install its packages and build the production bundle once.
echo.
echo ==========================================================
echo   React front-end setup (web\)
echo ==========================================================
if defined SKIP_WEB (
    echo Skipping the React build - Node.js / npm was not found earlier.
    echo After installing Node.js 20+, run:
    echo     cd web ^&^& npm ci ^&^& npm run build
    goto finish
)
pushd web
echo Installing npm dependencies...
call npm ci
if errorlevel 1 (
    echo npm ci failed - falling back to npm install...
    call npm install
    if errorlevel 1 (
        echo FAILED to install the React dependencies.
        popd
        pause
        exit /b 1
    )
)
echo Building the production bundle...
call npm run build
if errorlevel 1 (
    echo FAILED to build the React front-end.
    popd
    pause
    exit /b 1
)
popd

:finish
echo.
echo ==========================================================
echo   Installation complete. Launch the app with run.bat
echo ==========================================================
echo.
pause
endlocal
