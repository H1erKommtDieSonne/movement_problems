@echo off
cd /d "%~dp0"
echo Movement: http://127.0.0.1:8502
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false
pause
