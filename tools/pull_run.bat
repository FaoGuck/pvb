@echo off
chcp 65001 >nul
rem 按运行编号拉取（2026-12-09 起的默认拉取方式）：只拉某个云任务回传的文件，不遍历 Bucket。
rem 用法：pull_run.bat <workflow_id> [<workflow_id> ...] [full]      例：pull_run.bat pvb-p216-prep-1
rem 原理：每个任务都把回传清单写进 out/logs/<编号>_<任务>.collected.txt；先只拉 out/logs 里这个编号的文件，再按清单逐个 get。
rem 默认不拉 *.npz *.npy *.h5 *.pt、raw/、models/（与 pull_results.bat 相同）；full 只排除 *.npz 和 raw/。
rem pull_results.bat（全量同步，遍历整个 data/ out/，约 30 分钟）只在需要补齐时偶尔用。
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0pull_run.ps1" %*
