@echo off
rem Windows: buduje samodzielny plik wykonywalny Kostek.exe i pakuje do Kostek-windows.zip
rem Uzycie: build.bat
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ^>^> Brak .venv - uruchamiam setup.bat
    call setup.bat
    if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -c "import PyInstaller" >nul 2>nul
if errorlevel 1 (
    echo ^>^> Instaluje PyInstaller
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check pyinstaller
    if errorlevel 1 exit /b 1
)

echo ^>^> Buduje Kostek.exe (PyInstaller)
".venv\Scripts\pyinstaller.exe" kostek.spec --noconfirm
if errorlevel 1 exit /b 1

echo ^>^> Pakuje do dist\Kostek-windows.zip
if exist "dist\Kostek-windows.zip" del /f /q "dist\Kostek-windows.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\Kostek' -DestinationPath 'dist\Kostek-windows.zip'"
if errorlevel 1 exit /b 1

echo.
echo Gotowe!
echo   Plik wykonywalny: demo\dist\Kostek\Kostek.exe
echo   Gotowa paczka:    demo\dist\Kostek-windows.zip
endlocal
