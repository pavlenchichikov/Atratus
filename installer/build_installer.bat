@echo off
setlocal
set INSTALLER_DIR=%~dp0
set REPO_ROOT=%~dp0..
cd /d "%REPO_ROOT%"

set VERSION=%~1
if "%VERSION%"=="" set VERSION=1.0.0

echo =======================================================
echo  Building Atratus Windows Installer (v%VERSION%)
echo =======================================================

echo.
echo [1/4] Building native Windows launchers...
call "%REPO_ROOT%\launcher\build.bat"
if %errorlevel% neq 0 (
    echo [ERROR] Launcher build failed.
    exit /b %errorlevel%
)

echo.
echo [2/4] Staging application files...
powershell -NoProfile -ExecutionPolicy Bypass -File "%INSTALLER_DIR%stage_files.ps1" -RootDir "%REPO_ROOT%"
if %errorlevel% neq 0 (
    echo [ERROR] File staging failed.
    exit /b %errorlevel%
)

echo.
echo [3/4] Locating Inno Setup 6 compiler (ISCC.exe)...
set ISCC=
for /f "delims=" %%I in ('where iscc 2^>nul') do set "ISCC=%%I"
if "%ISCC%"=="" if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if "%ISCC%"=="" if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"

if "%ISCC%"=="" (
    echo [ERROR] Inno Setup 6 ^(ISCC.exe^) was not found.
    echo Install it via: winget install JRSoftware.InnoSetup
    exit /b 1
)
echo   [OK] Found: %ISCC%

echo.
echo [4/4] Compiling installer...
"%ISCC%" /DAppVersion=%VERSION% "%INSTALLER_DIR%atratus.iss"
if %errorlevel% neq 0 (
    echo [ERROR] ISCC compilation failed.
    exit /b %errorlevel%
)

set "OUT_VER=%INSTALLER_DIR%dist\Atratus-Setup-%VERSION%.exe"
set "OUT_LATEST=%INSTALLER_DIR%dist\Atratus-Setup.exe"
if exist "%OUT_VER%" (
    copy /Y "%OUT_VER%" "%OUT_LATEST%" >nul
)

echo.
echo =======================================================
echo  Installer build complete!
for %%F in ("%OUT_VER%" "%OUT_LATEST%") do (
    if exist "%%~F" echo   - %%~fF ^(%%~zF bytes^)
)
echo =======================================================
endlocal
