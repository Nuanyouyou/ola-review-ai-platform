@echo off
cd /d %~dp0
if exist .venv\Scripts\activate (
    call .venv\Scripts\activate
)
echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Ola FastAPI V2.4" cmd /k "uvicorn api.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
echo Starting Streamlit V2.0 Workbench on http://127.0.0.1:8602 ...
set OLA_API_BASE_URL=http://127.0.0.1:8000
streamlit run app\streamlit_v2_workbench.py --server.address=127.0.0.1 --server.port=8602
pause
