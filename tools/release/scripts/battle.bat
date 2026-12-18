@echo off
rem Skirmish: two bots fight on open ground. UNITS is the units a side;
rem fewer is easier on the GPU. Options given to this script go to ae-client.
set UNITS=2000
cd /d "%~dp0"
ae-client.exe --package skirmish.aegame --package mesas.aemap --battle --units %UNITS% %*
if not "%errorlevel%"=="0" (
  echo.
  echo ae-client failed; its messages are above.
  pause
)
