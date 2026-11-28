@echo off
REM Start the MaritimeSim2Real dashboard on http://localhost:8501
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe -m streamlit run dashboard\app.py --server.port 8501
) else (
    python -m streamlit run dashboard\app.py --server.port 8501
)
