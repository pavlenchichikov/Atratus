@echo off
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

echo [1/2] Building AtratusCli.exe (Interactive Console Launcher)...
"%CSC%" /target:exe /out:AtratusCli.exe /optimize+ launcher\src\CommandDefinition.cs launcher\src\CliProgram.cs
if %errorlevel% neq 0 (
    echo [ERROR] Failed to compile AtratusCli.exe
    pause
    exit /b %errorlevel%
)
echo      -> AtratusCli.exe created successfully in project root.

echo.
echo [2/2] Building AtratusHub.exe (Desktop GUI Dashboard)...
"%CSC%" /target:winexe /out:AtratusHub.exe /optimize+ /r:System.Windows.Forms.dll,System.Drawing.dll launcher\src\CommandDefinition.cs launcher\src\HubForm.cs launcher\src\HubProgram.cs
if %errorlevel% neq 0 (
    echo [ERROR] Failed to compile AtratusHub.exe
    pause
    exit /b %errorlevel%
)
echo      -> AtratusHub.exe created successfully in project root.

echo.
echo =======================================================
echo  Both executables built successfully!
echo   - AtratusHub.exe  (Desktop GUI Dashboard)
echo   - AtratusCli.exe  (Interactive TUI Terminal)
echo =======================================================
