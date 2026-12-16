@echo off
setlocal
title Install Robot Navigator on Quest
set "ADB=%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"
if not exist "%ADB%" set "ADB=adb.exe"
if not exist "%~dp0native\RobotNavigator.apk" (
    echo Build the APK with native\build.ps1 first.
    pause
    exit /b 1
)
echo Connect your Quest by USB and allow debugging inside the headset.
echo This installs Robot Navigator on the connected USB device.
"%ADB%" -d shell getprop ro.product.model | findstr /I /C:"Quest 3" >nul
if errorlevel 1 (
    echo No authorized Quest 3 found. Check Developer Mode, USB debugging and the cable.
    pause
    exit /b 1
)
"%ADB%" -d install -r "%~dp0native\RobotNavigator.apk"
if errorlevel 1 (
    echo Installation failed. Check the message above.
    pause
    exit /b 1
)
echo Installed. You can unplug the cable.
echo Now start Robot Navigator.bat, choose a map and press Quest 3. Then open
echo Robot Navigator in the headset, under Unknown Sources.
pause
