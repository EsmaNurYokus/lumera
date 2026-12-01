@echo off
REM Lumera arayuzunu baslatir: http://localhost:8501
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m streamlit run app\Home.py
