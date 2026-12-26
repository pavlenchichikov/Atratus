@echo off
setlocal
title Build Atratus Executable Launchers
color 0B
set SCRIPT_DIR=%~dp0
set ROOT_DIR=%~dp0..
cd /d "%ROOT_DIR%"

set CSC=C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe

if not exist "%CSC%" (
    echo [ERROR] csc.exe not found at %CSC%
    pause
    exit /b 1
)

set ICON_FLAG=
if exist "launcher\app.ico" (
    set ICON_FLAG=/win32icon:launcher\app.ico
)

echo [1/2] Building AtratusCli.exe (Interactive Console Launcher)...
"%CSC%" /target:exe /out:AtratusCli.exe %ICON_FLAG% /optimize+ launcher\src\Localization.cs launcher\src\CommandDefinition.cs launcher\src\CommandOptions.cs launcher\src\CliProgram.cs
if %errorlevel% neq 0 (
    echo [ERROR] Failed to compile AtratusCli.exe
    pause
    exit /b %errorlevel%
)
echo   [OK] AtratusCli.exe created successfully in project root.

echo.
echo [2/2] Building AtratusHub.exe (Desktop GUI Dashboard)...
"%CSC%" /target:winexe /out:AtratusHub.exe %ICON_FLAG% /optimize+ /r:System.Windows.Forms.dll,System.Drawing.dll,System.Web.Extensions.dll launcher\src\Localization.cs launcher\src\CommandDefinition.cs launcher\src\CommandOptions.cs launcher\src\OptionsDialog.cs launcher\src\ResultDialog.cs launcher\src\AdvancedSettingsPanel.cs launcher\src\HubForm.cs launcher\src\HubProgram.cs
if %errorlevel% neq 0 (
    echo [ERROR] Failed to compile AtratusHub.exe
    pause
    exit /b %errorlevel%
)
echo   [OK] AtratusHub.exe created successfully in project root.

echo.
echo =======================================================
echo  Both executables built successfully!
echo   - AtratusHub.exe  (Desktop GUI Dashboard)
echo   - AtratusCli.exe  (Interactive TUI Terminal)
echo =======================================================
endlocal
