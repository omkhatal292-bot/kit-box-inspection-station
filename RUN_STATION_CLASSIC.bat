@echo off
cd /d "%~dp0"
rem Old desktop window version of the station (same inspection, no web dashboard)
python station.py --classic
if errorlevel 1 pause