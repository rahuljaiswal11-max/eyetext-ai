@echo off
setlocal
cd /d "%~dp0\.."

echo === EyeText AI — Windows Launcher ===
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv
)

echo Installing / verifying dependencies...
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt

where tesseract >nul 2>nul
if errorlevel 1 (
    echo [NOTE] Tesseract OCR not found on PATH.
    echo        Install from https://github.com/UB-Mannheim/tesseract/wiki for live OCR.
)

echo Launching EyeText AI Desktop Studio...
".venv\Scripts\python.exe" src\desktop_app.py
