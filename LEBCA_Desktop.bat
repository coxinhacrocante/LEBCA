@echo off
setlocal
set "LEBCA_URL=http://192.168.1.116:8765"
set "PROFILE_DIR=%LOCALAPPDATA%\LEBCA_Desktop_Profile"
if not exist "%PROFILE_DIR%" mkdir "%PROFILE_DIR%"

if exist "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" (
    start "" "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --app=%LEBCA_URL% --window-size=1280,820 --user-data-dir="%PROFILE_DIR%"
    exit /b 0
)

if exist "C:\Program Files\Microsoft\Edge\Application\msedge.exe" (
    start "" "C:\Program Files\Microsoft\Edge\Application\msedge.exe" --app=%LEBCA_URL% --window-size=1280,820 --user-data-dir="%PROFILE_DIR%"
    exit /b 0
)

if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" (
    start "" "C:\Program Files\Google\Chrome\Application\chrome.exe" --app=%LEBCA_URL% --window-size=1280,820 --user-data-dir="%PROFILE_DIR%"
    exit /b 0
)

start "" "%LEBCA_URL%"
