@echo off
REM One-time setup: creates a virtual environment and installs the packages in requirements.txt
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup done. Next: run_dashboard.bat
pause
