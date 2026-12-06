@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem ===== Settings for this repo =====
set "REPO=AI-ML-Design"
set "DESC=My labs from an AI and machine learning engineering design course"
set "VISIBILITY=--private"

echo.
echo === Uploading %REPO% to your GitHub ===
echo.

rem ----- 1. Check Git and GitHub CLI are installed -----
where git >nul 2>nul
if errorlevel 1 (
  echo Git is not installed.
  echo Install it from https://git-scm.com/download/win then run this file again.
  goto :fail
)
where gh >nul 2>nul
if errorlevel 1 (
  echo GitHub CLI is not installed.
  echo Install it from https://cli.github.com then run this file again.
  goto :fail
)

rem ----- 2. Sign in to GitHub (only asks the first time) -----
gh auth status >nul 2>nul
if errorlevel 1 (
  echo You need to sign in to GitHub once. Follow the steps below.
  gh auth login --hostname github.com --git-protocol https --web
  if errorlevel 1 goto :fail
)
gh auth setup-git >nul 2>nul
for /f "delims=" %%u in ('gh api user --jq .login') do set "GHUSER=%%u"
for /f "delims=" %%i in ('gh api user --jq .id') do set "GHID=%%i"
if not defined GHUSER (
  echo Could not read your GitHub username. Check your internet and try again.
  goto :fail
)

rem ----- 3. Save the files in Git, one step per lab (first run only) -----
if not exist ".git" (
  git init -q
  git symbolic-ref HEAD refs/heads/main
  git config core.safecrlf false
  call :set_name
  call :commit "README.md .gitignore .gitattributes PUSH_TO_GITHUB.bat" "Add README and upload script"
  call :commit "lab01-python-basics" "Add Lab 1: Python basics, images and sound"
  call :commit "lab02-audio-and-images" "Add Lab 2: how sound and pictures are stored as numbers"
  call :commit "lab03-arduino-sound-meter" "Add Lab 3: microcontroller sound meter and clap counter"
  call :commit "lab04-digit-recognizer" "Add Lab 4: neural network that reads handwritten digits"
  call :commit "lab05-word-recognition" "Add Lab 5: spoken word recognition and voice password door"
  call :commit "lab06-voice-door-tuning" "Add Lab 6: retrain the voice door and pick the best settings"
)
call :set_name
git config core.safecrlf false
git add -A
git diff --cached --quiet
if errorlevel 1 git commit -q -m "Update files"

rem ----- 4. Make the repo on GitHub if it is not there yet -----
gh repo view "%GHUSER%/%REPO%" >nul 2>nul
if errorlevel 1 (
  echo Creating %GHUSER%/%REPO% on GitHub ...
  gh repo create "%REPO%" %VISIBILITY% --description "%DESC%"
  if errorlevel 1 goto :fail
)
git remote remove origin >nul 2>nul
git remote add origin "https://github.com/%GHUSER%/%REPO%.git"

rem ----- 5. Upload -----
git config http.postBuffer 524288000
git push -u origin main
if errorlevel 1 goto :fail

echo.
echo Done! See it here: https://github.com/%GHUSER%/%REPO%
if /i not "%~1"=="nopause" pause
exit /b 0

:fail
echo.
echo Something went wrong. Read the message above, fix it, then run this file again.
if /i not "%~1"=="nopause" pause
exit /b 1

rem Use your GitHub name for the commits if Git has no name set.
rem The email is always GitHub's private no-reply address, so your real email stays hidden.
:set_name
git config user.name >nul 2>nul
if errorlevel 1 git config user.name "%GHUSER%"
git config user.email "%GHID%+%GHUSER%@users.noreply.github.com"
exit /b 0

:commit
git add -- %~1
git diff --cached --quiet
if errorlevel 1 git commit -q -m "%~2"
exit /b 0
