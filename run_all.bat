@echo off
REM run the whole project on windows: double click this file, or type run_all.bat
cd /d "%~dp0"

if not exist .venv (
    echo creating virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat

echo installing requirements...
pip install -q -r requirements.txt

python src\run_all.py
if errorlevel 1 (
    echo something went wrong, see the error above
    pause
    exit /b 1
)
echo done. charts are in images\, results in results\
pause
