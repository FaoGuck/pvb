@echo off
rem 来自 S2R 505b298 的 tools/push_*.bat，2026-11-26 复制并改前缀为 pvb/
chcp 65001 >nul
rem P117 (2026-12-08): upload data\interim\{d1,d4}\qc_p117  ->  Bucket pvb/data/interim/{d1,d4}/qc_p117/ (only new/changed, never deletes)
rem Requires a WinSCP saved site named below, with the Secret Key saved.
setlocal
set "SITE=C:\Users\Admin（无密码）\Desktop/s2r-bucket"
set "REMOTE=/tenant-vww8n20rmcahx6ur-20260904-1fbu/pvb"
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"

set "WINSCP=%ProgramFiles(x86)%\WinSCP\WinSCP.com"
if not exist "%WINSCP%" set "WINSCP=%ProgramFiles%\WinSCP\WinSCP.com"
if not exist "%WINSCP%" set "WINSCP=%LOCALAPPDATA%\Programs\WinSCP\WinSCP.com"
if not exist "%WINSCP%" set "WINSCP=D:\Apps\WinSCP\WinSCP\WinSCP.com"
if not exist "%WINSCP%" (
  echo WinSCP.com not found. Edit the WINSCP line in this file.
  pause
  exit /b 1
)
if not exist "%ROOT%\out\logs" mkdir "%ROOT%\out\logs"
"%WINSCP%" /log="%ROOT%\out\logs\winscp_push_p117.log" /command ^
  "option reconnecttime 120" ^
  "open ""%SITE%"" -timeout=60" ^
  "option batch continue" ^
  "mkdir ""%REMOTE%/data/interim/d1/qc_p117""" ^
  "mkdir ""%REMOTE%/data/interim/d4/qc_p117""" ^
  "option batch abort" ^
  "synchronize remote ""%ROOT%\data\interim\d1\qc_p117"" ""%REMOTE%/data/interim/d1/qc_p117""" ^
  "synchronize remote ""%ROOT%\data\interim\d4\qc_p117"" ""%REMOTE%/data/interim/d4/qc_p117""" ^
  "ls ""%REMOTE%/data/interim/d1/qc_p117""" ^
  "ls ""%REMOTE%/data/interim/d4/qc_p117""" ^
  "exit"
if errorlevel 1 (echo PUSH_P117 FAILED & exit /b 1)
echo PUSH_P117 OK
