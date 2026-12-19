@echo off
rem EMRDM cloud removal demo (Windows). The first run installs the packages and downloads the weights.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3 -m venv .venv || goto :fail
.venv\Scripts\python -m pip install -q --disable-pip-version-check -r requirements.txt || goto :fail
.venv\Scripts\python get_weights.py || goto :fail
.venv\Scripts\python demo\app.py --open %*
goto :eof
:fail
echo Setup failed. Python 3.11 or newer is needed: https://www.python.org/downloads/
pause
