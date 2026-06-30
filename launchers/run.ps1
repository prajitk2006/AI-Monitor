# Vision Monitor — PowerShell Launcher
$Host.UI.RawUI.WindowTitle = "Vision Monitor — AI Patient Surveillance"

Write-Host ""
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host "   VISION MONITOR — AI Patient Surveillance System" -ForegroundColor Cyan
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "   Starting services..." -ForegroundColor Yellow
Write-Host ""

# Change to the project root directory
Set-Location -Path (Split-Path $PSScriptRoot -Parent)

# Check Python is available
try {
    python --version | Out-Null
} catch {
    Write-Host "  [ERROR] Python not found. Please install Python and try again." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if model exists, train if not
if (-Not (Test-Path "models/activity_model.pkl")) {
    Write-Host "  [INFO] Activity model not found. Training now..." -ForegroundColor Yellow
    Write-Host ""
    python models/train.py
    Write-Host ""
}

Write-Host "  [OK] Model ready." -ForegroundColor Green
Write-Host "  [INFO] Launching Vision Monitor on http://127.0.0.1:5000" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Open your browser and navigate to: http://127.0.0.1:5000" -ForegroundColor White
Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor Yellow
Write-Host "  ============================================================" -ForegroundColor Cyan
Write-Host ""

python app.py
