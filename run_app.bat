@echo off
cd /d %~dp0
if exist .venv\Scripts\activate (
    call .venv\Scripts\activate
)
streamlit run app\streamlit_app.py --server.address=127.0.0.1 --server.port=8601
pause
