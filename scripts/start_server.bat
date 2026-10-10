@echo off
cd /d "%~dp0..\src\backend"
start "dnn-surgeon server" cmd /k call "%~dp0..\runserver.bat"
ping -n 4 127.0.0.1 >nul
start "" http://127.0.0.1:8000
