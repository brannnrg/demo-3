@echo off
cd /d "%~dp0"
if exist "..\web_aplikasi_harga_rumah\.venv\Scripts\streamlit.exe" (
    "..\web_aplikasi_harga_rumah\.venv\Scripts\streamlit.exe" run app.py
) else (
    streamlit run app.py
)
pause
