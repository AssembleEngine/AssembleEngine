@echo off
rem Skirmish: two bots fight over a causeway across a river. UNITS is the
rem units a side; fewer is easier on the GPU. Options given to this script go
rem to ae-client.
set UNITS=2000
cd /d "%~dp0"
ae-client.exe --package skirmish.aegame --package mesas.aemap --battle2 --units %UNITS% %*
if not "%errorlevel%"=="0" (
  echo.
  echo ae-client failed; its messages are above.
  pause
)
