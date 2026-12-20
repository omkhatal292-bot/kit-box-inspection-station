@echo off
cd /d "%~dp0"
rem Starts the inspection station with the web dashboard (http://localhost:5050)
python web_station.py
if errorlevel 1 pause