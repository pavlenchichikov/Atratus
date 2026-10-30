@echo off
setlocal
set PY=C:\Users\User\anaconda3\envs\torch_gpu\python.exe
if not exist "%PY%" set PY=C:\Users\User\anaconda3\envs\jackpot_gpu\python.exe

if "%~1"=="" (
    echo Usage:
    echo   rollback_rl.bat --status     ^(check status ^& integrity^)
    echo   rollback_rl.bat --dry-run    ^(preview rollback^)
    echo   rollback_rl.bat --rollback   ^(remove all RL modules ^& lab files^)
    echo.
    "%PY%" "%~dp0rollback_rl.py" --status
    exit /b %ERRORLEVEL%
)

"%PY%" "%~dp0rollback_rl.py" %*
exit /b %ERRORLEVEL%
