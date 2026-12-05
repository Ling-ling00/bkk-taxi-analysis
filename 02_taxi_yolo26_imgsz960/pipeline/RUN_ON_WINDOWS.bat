@echo off
title Taxi YOLO26s - setup, train, evaluate, predict
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows.ps1"
echo.
echo Finished. Log: %~dp0..\outputs\logs\windows_run_config.log
echo Comparison: %~dp0..\train\comparison.md
pause
