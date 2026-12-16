@echo off
pushd "%~dp0.."
python -B -m quest.lan --forget
popd
pause
