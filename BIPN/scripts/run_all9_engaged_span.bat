@echo off
rem BIPN with all 9 AniList behaviors + engaged_span (cut-off 17 days), all users. Double-click to run.
rem Behaviors: planning, current, paused, completed, repeating, dropped, dislike, neutral,
rem engaged_span, like (target). engaged_span: status is not PLANNING and at least 17 days lie
rem between created_at and updated_at (1,337,297 rows on all users). 17 days is the cut-off kept by
rem the like + engaged_span search (docs silent_drop_and_engaged_span.md); it has not been searched
rem on top of the 9 behaviors.
rem
rem Settings are the all9 baseline (docs BIPN_ALL9_BASELINE.md): beta (--log_reg) 0.3,
rem L2 (--reg_weight) 0.001, --graph paper --reg lightgcn, lr 0.001, batch 1024, patience 10.
rem Compare with all9 alone on all users: val NDCG@20 0.2204 / test 0.2220.
rem
rem Steps (finished steps are skipped, so it is safe to close and run again; a stopped
rem training run goes on from its last save, every 30 minutes):
rem   1. convert the CSVs: data\AniList_all_span (all users, about 2 minutes)
rem   2. train on all users: about 2 hours an epoch on an RTX 4060, about 20 epochs (2 days)
rem The PC is kept awake while it trains (the screen may still turn off).
rem Training output goes to logs\all9_span_<run>.txt at the top of the repository.
rem Result: check_point\all9span17_full_b0.3_l2_0.001_result.json
setlocal
title BIPN all 9 behaviors + engaged_span 17 days
cd /d "%~dp0.."
set "LOGDIR=%~dp0..\..\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist check_point mkdir check_point
set "WORKERS=2"
if not defined EPOCHS set "EPOCHS=500"
set "RUN=all9span17_full_b0.3_l2_0.001"

set "PYEXE="
for /f "delims=" %%i in ('py -3.10 -c "import sys; print(sys.executable)" 2^>nul ^<nul') do set "PYEXE=%%i"
if not defined PYEXE goto fail_python

set "CSV=%USERPROFILE%\Downloads\AniList_split_scaled_like_20261128"
if not "%~1"=="" set "CSV=%~1"
if not exist "%CSV%\train.csv" (
    echo The folder with train.csv, validation.csv and test.csv was not found:
    echo   %CSV%
    set /p "CSV=Paste the folder path and press Enter: "
)
if not exist "%CSV%\train.csv" goto fail_csv
if not exist "%CSV%\validation.csv" goto fail_csv
if not exist "%CSV%\test.csv" goto fail_csv
echo CSVs: %CSV%

rem 1. data
call :convert AniList_all_span || goto failed

rem 2. all users
call :train AniList_all_span %RUN% || goto failed
echo.
echo   all9 alone on all users:                    val NDCG@20 0.2204  R@20 0.3619   test NDCG@20 0.2220  R@20 0.3636
goto done

:convert
if exist "data\%~1\split_report.txt" (
    echo [done already] convert %~1
    exit /b 0
)
echo [%time:~0,8%] converting %~1 (about 2 minutes) ...
"%PYEXE%" data\AniList\data_process.py --train "%CSV%\train.csv" --validation "%CSV%\validation.csv" --test "%CSV%\test.csv" --out "data\%~1" --behaviors all --extra engaged_span --cutoff 17 %2 %3 %4 %5 > "%LOGDIR%\all9_span_convert_%~1.txt" 2>&1
if errorlevel 1 (
    echo ERROR: the conversion failed, see logs\all9_span_convert_%~1.txt
    exit /b 1
)
exit /b 0

:train
if exist "check_point\%~2_result.json" (
    echo [done already] %~2
    call :show %~2
    exit /b 0
)
set "DN=%~1"
set "DN=anilist_%DN:AniList_=%"
rem keep the PC awake while main.py with this model name runs (the screen may still turn off)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$s = Add-Type -Name KeepAwake -Namespace Bipn -PassThru -MemberDefinition '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint f);'; [void]$s::SetThreadExecutionState([uint32]2147483649); Start-Sleep 120; while (Get-CimInstance Win32_Process -Filter \"Name like 'python%%'\" | Where-Object { $_.CommandLine -like '*--model_name %~2 *' }) { Start-Sleep 60 }"
echo [%time:~0,8%] training %~2 (progress: logs\all9_span_%~2.txt) ...
echo   It runs for about 2 days. Leave this window open; the PC is kept awake while it trains.
echo   Closing the window stops the training; run this file again to go on from the last save.
"%PYEXE%" codes\main.py --data_name %DN% --data_dir ./data/%~1 --device cuda:0 --graph paper --reg lightgcn --reg_weight 0.001 --log_reg 0.3 --lr 0.001 --decay 0 --batch_size 1024 --epochs %EPOCHS% --patience 10 --num_workers %WORKERS% --model_name %~2 --resume --save_minutes 30 >> "%LOGDIR%\all9_span_%~2.txt" 2>&1
if not exist "check_point\%~2_result.json" (
    echo ERROR: %~2 did not finish, see logs\all9_span_%~2.txt. Run this file again to go on from the last save.
    exit /b 1
)
call :show %~2
exit /b 0

:show
"%PYEXE%" -c "import json,sys; r=json.load(open('check_point/'+sys.argv[1]+'_result.json')); v,t=r['validation'],r['test']; print('  %%-42s best epoch %%3d   val NDCG@20 %%.4f  R@20 %%.4f   test NDCG@20 %%.4f  R@20 %%.4f' %% (sys.argv[1], r['best_epoch'], v['ndcg@20'], v['recall@20'], t['ndcg@20'], t['recall@20']))" %1
exit /b 0

:fail_python
echo ERROR: Python 3.10 was not found (py -3.10).
goto failed

:fail_csv
echo ERROR: train.csv, validation.csv and test.csv must all be in: %CSV%
goto failed

:failed
echo.
pause
exit /b 1

:done
echo.
echo Finished.
pause
exit /b 0
