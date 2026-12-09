@echo off
chcp 65001 >nul
rem 来自 S2R 505b298 的 tools/pull_*.bat，2026-11-26 复制并改前缀为 pvb/
rem 2026-12-09 起：不带参数 = 快速拉取新结束的运行（见下面 setlocal 后的说明）；只要某一次运行用 pull_run.bat <运行编号>
rem Download Bucket pvb/data/ and pvb/out/  ->  local data\ and out\   (only new/changed files, never deletes)
rem data/raw/ (42 GB) is excluded on purpose.
rem Big binary intermediates (*.h5 *.npy *.pt) stay in the Bucket by default (external link is ~2-4 MB/s); *.npz always stays there.
rem   pull_results.bat sync     -> full traversal: reports, tables, logs, figures only (~30 min)
rem   pull_results.bat full     -> also the big files (S3 alone is ~9 GB, ~1 hour)
rem   pull_results.bat meta     -> also small sidecars under data/raw/ (*.json *.tsv *.txt *.vhdr *.vmrk CHANGES README*, av_ccep ccepData_*.mat ~22 MB), no signal files
rem   data/raw/_manifest/ and data/raw/_logs/ are always pulled (download lists, logs)  [PVB 2026-11-26]
setlocal
rem 2026-12-09：不带参数 = 快速拉取：只拉“上次拉取之后新结束的运行”回传的文件（按 out/logs/*.collected.txt，记在 out/logs/_pull_done.txt），
rem 只列 out/logs 一个目录，不遍历 Bucket，十几秒。要遍历整个 data/ out/ 补齐时用 pull_results.bat sync（约 30 分钟）；full / meta 也走遍历
if "%~1"=="" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0pull_run.ps1"
  pause
  exit /b
)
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
rem *.npz (embeddings fm/ fmx/, P208 samples, labels ~ 50 GB and growing) are NEVER pulled, not even with "full":
rem   they are only used on the cloud, and local disk is limited (Yunkai 2026-12-03). Get a single file with a WinSCP "get" if really needed.
set "MASK=| raw/; s2r_ref/; models/; *.h5; *.npy; *.npz; *.pt; *.safetensors; *.filepart"
if /i "%~1"=="full" set "MASK=| raw/; s2r_ref/; *.npz; *.filepart"
set RAWMETA=
if /i "%~1"=="meta" set RAWMETA="synchronize local -filemask=""*.json; *.tsv; *.txt; *.vhdr; *.vmrk; CHANGES; README*; ccepData_V1.mat; ccepData_V2.mat; ccepData_init.mat | *.filepart"" ""%ROOT%\data\raw"" ""%REMOTE%/data/raw"""
if not exist "%ROOT%\data\raw\_manifest" mkdir "%ROOT%\data\raw\_manifest"
if not exist "%ROOT%\data\raw\_logs" mkdir "%ROOT%\data\raw\_logs"
if not exist "%ROOT%\out\logs" mkdir "%ROOT%\out\logs"
if not exist "%ROOT%\data" mkdir "%ROOT%\data"

echo Remote: %REMOTE%/data/ and /out/
echo "Exclude: %MASK%"
echo Local : %ROOT%\data and %ROOT%\out
rem Start a fresh log each run, so the skipped-file check below only sees this run
if exist "%ROOT%\out\logs\winscp_pull.log" del "%ROOT%\out\logs\winscp_pull.log"
"%WINSCP%" /log="%ROOT%\out\logs\winscp_pull.log" /command ^
  "option reconnecttime 120" ^
  "open ""%SITE%"" -timeout=60" ^
  "option batch continue" ^
  "mkdir ""%REMOTE%/data""" ^
  "mkdir ""%REMOTE%/out""" ^
  "synchronize local -filemask=""%MASK%"" ""%ROOT%\data"" ""%REMOTE%/data""" ^
  "synchronize local -filemask=""%MASK%"" ""%ROOT%\out"" ""%REMOTE%/out""" ^
  "synchronize local ""%ROOT%\data\raw\_manifest"" ""%REMOTE%/data/raw/_manifest""" ^
  "synchronize local ""%ROOT%\data\raw\_logs"" ""%REMOTE%/data/raw/_logs""" ^
  %RAWMETA% ^
  "exit"
set "RC=%ERRORLEVEL%"
echo.
rem 2026-12-09：WinSCP 6.7 把“被 filemask 排除”（raw/、*.npz…）也记成 (ESkipFile)，紧跟在 "excluded from transfer" 后面 → 不算；
rem 只有前一行不是 excluded 的 (ESkipFile) 才是真的没更新（文件被占用等）
powershell -NoProfile -Command "$l=Get-Content -LiteralPath '%ROOT%\out\logs\winscp_pull.log' -Encoding UTF8; $n=0; for($i=1;$i -lt $l.Count;$i++){ if($l[$i] -like '*(ESkipFile)*' -and $l[$i-1] -notlike '*excluded from transfer*'){ $n++ } }; exit [int]($n -gt 0)"
if errorlevel 1 goto skipped
if not "%RC%"=="0" (echo PULL FINISHED WITH ERRORS - see out\logs\winscp_pull.log) else (echo PULL OK)
goto done
:skipped
echo WARNING: these files were NOT updated. Close any program that has them open, e.g. an image viewer, then run again:
powershell -NoProfile -Command "$l=Get-Content -LiteralPath '%ROOT%\out\logs\winscp_pull.log' -Encoding UTF8; for($i=1;$i -lt $l.Count;$i++){ if($l[$i] -like '*(ESkipFile)*' -and $l[$i-1] -notlike '*excluded from transfer*'){ $l[$i-1] } }"
:done
pause
