@echo off
REM ─────────────────────────────────────────────────────────────────
REM  Virtual Receptionist — Chrome Dev Launcher (window normal)
REM  Sama seperti start-kiosk.bat TAPI bukan fullscreen kiosk mode
REM  Cocok untuk testing/demo tanpa kiosk penuh.
REM ─────────────────────────────────────────────────────────────────

SET URL=http://127.0.0.1:8000

SET CHROME="C:\Program Files\Google\Chrome\Application\chrome.exe"
IF NOT EXIST %CHROME% SET CHROME="C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"

start "" %CHROME% ^
  --autoplay-policy=no-user-gesture-required ^
  --disable-infobars ^
  --no-first-run ^
  --app=%URL%
