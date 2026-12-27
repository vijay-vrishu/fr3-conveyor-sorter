@echo off
cd /d "%~dp0"
where uv >nul 2>nul
if %errorlevel%==0 (
  uv run src\run_sorting.py
) else (
  "%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe" run src\run_sorting.py
)
echo.
echo Outputs saved to: %~dp0outputs\
pause
