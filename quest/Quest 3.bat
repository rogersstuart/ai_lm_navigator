@echo off
setlocal
title Robot Navigator - Quest 3
echo.
echo  [C] Stereo test card and God mode practice room - CPU only
echo  [S] Start a separate MuJoCo simulator - uses the GPU
echo  [W] Watch running desktop simulation - read only, uses GPU
echo      Open Robot Navigator Live.bat and load a room first.
echo  [G] Grasp lab - CPU gripper practice with a movable block
echo  [Q] Quit
choice /C CSWGQ /N /M "Choose C, S, W, G or Q: "
if errorlevel 5 exit /b
if errorlevel 4 (
    set "MODULE=quest.bench"
    goto profile
)
if errorlevel 3 (
    set "MODULE=quest.watch"
    goto profile
)
if errorlevel 2 (set "MODULE=quest.server") else (set "MODULE=quest.check")
echo.
echo  [L] Standalone Quest app over Wi-Fi - automatic PC discovery
echo  [U] Connect the Quest by USB using adb reverse on port 8773
echo  [D] Desktop preview only
echo  [Q] Quit
choice /C LUDQ /N /M "Choose L, U, D or Q: "
if errorlevel 4 exit /b
if errorlevel 3 goto launch
if errorlevel 2 goto usb
:profile
echo.
echo  [B] Balanced - 1152 x 1152 per eye, quality 92
echo  [F] Faster - 896 x 896 per eye, quality 90
echo  [H] High detail - 1536 x 1536 per eye, quality 95
choice /C BFH /N /T 5 /D B /M "Stream profile (defaults to B in 5 seconds): "
set "NAV_QUEST_PROFILE=balanced"
if errorlevel 2 set "NAV_QUEST_PROFILE=smooth"
if errorlevel 3 set "NAV_QUEST_PROFILE=detail"
pushd "%~dp0.."
set "MODE="
if "%MODULE%"=="quest.check" set "MODE=--check"
if "%MODULE%"=="quest.watch" set "MODE=--watch"
if "%MODULE%"=="quest.bench" set "MODE=--bench"
python -B -m quest.lan %MODE%
if errorlevel 1 pause
popd
exit /b
:usb
set "ADB=%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
if not exist "%ADB%" set "ADB=adb.exe"
"%ADB%" -d reverse tcp:8773 tcp:8773
if errorlevel 1 (
    echo Check the USB cable, USB debugging authorization and Android Platform Tools.
    pause
    exit /b 1
)
:launch
echo.
echo When ready, open http://localhost:8773/ in the chosen browser.
echo Close the other preview before switching devices. Press Ctrl+C to stop.
wsl.exe --cd "%~dp0.." -- bash -c "exec \"${NAV_VENV:-$HOME/.venvs/ai_lm_navigator}/bin/python\" -B -m %MODULE%"
if errorlevel 1 pause
