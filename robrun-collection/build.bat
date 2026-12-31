@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || exit /b 1
)

".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller || exit /b 1

".venv\Scripts\pyinstaller.exe" ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --name RobRunCollections ^
    --add-data "data;data" ^
    --add-data "cache\metaforge-rob-run;cache\metaforge-rob-run" ^
    app.py || exit /b 1

echo.
echo Built: dist\RobRunCollections.exe
pause
