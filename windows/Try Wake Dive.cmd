@echo off
setlocal
title Wake Dive - Blood for Windows
if not exist "%~dp0build\0.5.0\WakeDive.exe" (
    echo Run build.ps1 first.
    pause
    exit /b 2
)
start "" "%~dp0build\0.5.0\WakeDive.exe"
