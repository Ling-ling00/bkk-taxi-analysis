@echo off
title Taxi YOLO26s - experiment imgsz960
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows.ps1" -Config "experiments\imgsz960.yaml"
echo.
echo Finished. Log: %~dp0..\outputs\logs\windows_run_imgsz960.log
echo Comparison: %~dp0..\train\comparison.md
pause
