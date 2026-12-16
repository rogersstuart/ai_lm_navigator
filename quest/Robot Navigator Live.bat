@echo off
setlocal
title Robot Navigator - Desktop with Quest support
set "WSLENV=OPENAI_API_KEY:%WSLENV%"
wsl.exe --cd "%~dp0.." -- bash -c "exec \"${NAV_VENV:-$HOME/.venvs/ai_lm_navigator}/bin/python\" -B -m quest.desktop --port 8766 %*"
if errorlevel 1 pause
