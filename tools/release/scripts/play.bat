@echo off
rem Skirmish: you against the bot, a small start on a 2 km map.
rem The camera starts over your base.
rem Options given to this script go to ae-client.
cd /d "%~dp0"
ae-client.exe --package skirmish.aegame --package crossing.aemap --camera 330,330,260,3.927,0.8 %*
if not "%errorlevel%"=="0" (
  echo.
  echo ae-client failed; its messages are above.
  pause
)
