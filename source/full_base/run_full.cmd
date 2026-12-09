@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create .venv and run setup_all.py as described in README_FULL.md.
  exit /b 1
)
".venv\Scripts\python.exe" -u full_suite.py --output "results\full_%RANDOM%"
exit /b %ERRORLEVEL%
