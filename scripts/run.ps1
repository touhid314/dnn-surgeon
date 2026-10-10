Set-Location "$PSScriptRoot\..\src\backend"
$serverPython = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $serverPython)) { $serverPython = 'python' }
& $serverPython -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
