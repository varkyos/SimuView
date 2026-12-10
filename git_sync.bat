@echo off
setlocal
cd /d "%~dp0"

:MENU
cls
echo ============================================
echo   SimuView - GitHub Sync Menu
echo ============================================
echo.
echo   [1] Pull from GitHub (git pull)
echo   [2] Push to GitHub   (add, commit, push)
echo   [3] Check Git Status
echo   [4] Exit
echo.
set /p "CHOICE=Select an option (1-4): "

if "%CHOICE%"=="1" goto DO_PULL
if "%CHOICE%"=="2" goto DO_PUSH
if "%CHOICE%"=="3" goto DO_STATUS
if "%CHOICE%"=="4" goto EOF

echo.
echo Invalid selection. Please choose 1, 2, 3, or 4.
timeout /t 2 >nul
goto MENU

:DO_PULL
echo.
echo Pulling latest changes from GitHub...
git pull
if errorlevel 1 (
    echo.
    echo [ERROR] git pull failed.
) else (
    echo.
    echo [OK] Pull complete.
)
echo.
pause
goto MENU

:DO_PUSH
echo.
echo Current changes:
git status --short
echo.
set "COMMIT_MSG="
set /p "COMMIT_MSG=Enter commit message (leave blank for 'Update SimuView'): "
if "%COMMIT_MSG%"=="" set "COMMIT_MSG=Update SimuView"

echo.
echo Staging all changes...
git add -A
git commit -m "%COMMIT_MSG%"
if errorlevel 1 (
    echo.
    echo [INFO] Nothing new to commit, or commit failed. Attempting push anyway...
)

echo.
echo Pushing to GitHub...
git push
if errorlevel 1 (
    echo.
    echo [ERROR] git push failed.
) else (
    echo.
    echo [OK] Push complete.
)
echo.
pause
goto MENU

:DO_STATUS
echo.
git status
echo.
echo Recent commits:
git log -n 5 --oneline
echo.
pause
goto MENU

:EOF
endlocal
exit /b 0
