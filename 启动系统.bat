@echo off
cd /d "%~dp0"
chcp 65001 >nul

set "PY="
py -3 -c "import sys" >nul 2>&1 && set "PY=py -3"
if not defined PY (
    python -c "import sys" >nul 2>&1 && set "PY=python"
)
if not defined PY goto NO_PYTHON

%PY% run.py
pause
exit /b 0

:NO_PYTHON
echo.
echo [ERROR] Python 3.8+ not found.
echo.
echo   1. Download from https://www.python.org/downloads/
echo   2. During setup, check "Add Python to PATH"
echo   3. Restart this script
echo.
pause
exit /b 1
