@echo off
REM ─────────────────────────────────────────────────────────────────
REM  Virtual Receptionist — Chrome Kiosk Launcher
REM  Jalankan file ini untuk membuka kiosk dengan audio otomatis penuh
REM  (tidak perlu klik/tap untuk mengaktifkan suara)
REM ─────────────────────────────────────────────────────────────────

SET URL=http://127.0.0.1:8000

REM Cari Chrome di lokasi default
SET CHROME="C:\Program Files\Google\Chrome\Application\chrome.exe"
IF NOT EXIST %CHROME% SET CHROME="C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"

REM Flag kunci:
REM   --kiosk                             : fullscreen, tidak ada UI browser
REM   --autoplay-policy=no-user-gesture-required : BYPASS blokir autoplay/TTS
REM   --disable-infobars                  : hilangkan notifikasi "dikontrol otomatis"
REM   --disable-session-crashed-bubble    : hilangkan popup crash recovery
REM   --disable-features=TranslateUI      : nonaktifkan popup terjemahan

start "" %CHROME% ^
  --kiosk ^
  --autoplay-policy=no-user-gesture-required ^
  --disable-infobars ^
  --disable-session-crashed-bubble ^
  --disable-features=TranslateUI ^
  --no-first-run ^
  --disable-default-apps ^
  --disable-extensions ^
  --disable-popup-blocking ^
  --disable-save-password-bubble ^
  --disable-translate ^
  %URL%
