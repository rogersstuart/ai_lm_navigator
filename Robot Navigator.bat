@echo off
title Robot Navigator
rem Starts the app inside WSL and opens its window. Passes OPENAI_API_KEY along if Windows has it.
set "WSLENV=OPENAI_API_KEY:%WSLENV%"
wsl.exe --cd "%~dp0." -- bash -c "exec \"${NAV_VENV:-$HOME/.venvs/ai_lm_navigator}/bin/python\" app.py %*"
if errorlevel 1 pause
