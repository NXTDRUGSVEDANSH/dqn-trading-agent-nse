@echo off
REM Starts the dashboard at http://localhost:8501
call .venv\Scripts\activate
python -m streamlit run dashboard.py
