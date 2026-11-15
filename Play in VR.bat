@echo off
rem Magic Carpet VR: start your VR runtime (SteamVR or the Meta app) first, with the headset and both controllers on
cd /d "%~dp0"
set EXE=mcvr.exe
if not exist "%EXE%" set EXE=build\Release\mcvr.exe
if not exist "%EXE%" (
    echo mcvr.exe not found
    pause
    exit /b 1
)
start "" "%EXE%" --vr
