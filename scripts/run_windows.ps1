# EyeText AI — Windows PowerShell Setup & Launcher
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "=== EyeText AI — Windows Studio ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

Write-Host "Installing dependencies..."
& ".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt

if (-not (Get-Command tesseract -ErrorAction SilentlyContinue)) {
    Write-Warning "Tesseract OCR not found on PATH. Install UB-Mannheim Tesseract for live OCR."
}

& ".venv\Scripts\python.exe" src\desktop_app.py
