@echo off
setlocal
set "server_python=python"
if exist "%~dp0..\.venv\Scripts\python.exe" set "server_python=%~dp0..\.venv\Scripts\python.exe"
pushd "%~dp0..\src\backend"
if errorlevel 1 exit /b 1

echo Inspector: http://127.0.0.1:8000/
echo Press Ctrl+C to stop the server.
"%server_python%" -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
set "server_exit=%errorlevel%"

popd
if not "%server_exit%"=="0" pause
exit /b %server_exit%
