@echo off
REM Starts GeoCognitive. The first run creates a virtual environment and installs the packages.
REM Options are passed on:  run.bat --offline   run.bat --port 8700   run.bat --no-browser
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo Creating the virtual environment...
    py -3.11 -m venv .venv 2>nul || python -m venv .venv
    if not exist "%PY%" (
        echo.
        echo Python was not found. Install Python 3.11 from python.org, tick "Add to PATH" and run this file again.
        pause
        exit /b 1
    )
)

REM Install only when something is missing, so later starts stay fast.
"%PY%" -c "from importlib.util import find_spec as f; import sys; sys.exit(any(f(m) is None for m in ('fastapi','uvicorn','torch','transformers','pandas','pyarrow','sklearn','statsmodels','yfinance','feedparser','xlrd')))"
if errorlevel 1 (
    echo Installing packages. This happens once and can take several minutes...
    "%PY%" -m pip install --upgrade pip
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo The installation failed. Check the internet connection and run this file again.
        pause
        exit /b 1
    )
)

echo Starting GeoCognitive. Your browser opens when it is ready. Press Ctrl+C here to stop.
"%PY%" src\server.py %*
if errorlevel 1 pause
endlocal
