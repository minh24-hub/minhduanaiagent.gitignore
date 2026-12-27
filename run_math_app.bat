@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run "math_app (1).py" --server.address 0.0.0.0 --server.port 8501
) else (
    py -m streamlit run "math_app (1).py" --server.address 0.0.0.0 --server.port 8501
)
pause