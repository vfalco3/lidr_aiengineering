@echo off
cd /d "%~dp0"
uv run python arrancar.py
set STATUS=%ERRORLEVEL%
echo.
echo Codigo de salida: %STATUS%
pause
exit /b %STATUS%
