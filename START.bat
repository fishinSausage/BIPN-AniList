@echo off
rem AniList baselines: everything in one go. Double-click to run.
rem
rem   stage 1  LightGCN grid search: 20 combinations; keeps the best hyper-parameters,
rem            their result and the weights (LightGCN\results)
rem   stage 2  plain BIPN, "like" as its only behavior: one training run
rem            (BIPN\check_point\anilist_likes_result.json)
rem   stage 3  cut-off search of the derived behavior recently_read:
rem            step 1  the latest 10, 20, ... 90 percent of each user's rows, on a sample
rem                    of the users (about 3,500); the best 3 become the candidates
rem            step 2  the 3 candidates on all users; the best one is kept
rem            each compared with plain BIPN on the same users
rem            (BIPN\recently_read_search_results.csv, BIPN\recently_read_search_best.json)
rem   stage 4  cut-off search of the derived behavior liked_author (a title by an author
rem            the user likes, judged by the user's other titles by that author): the
rem            cut-offs above 0, 20, 40, 50 and 90 percent, each on all users; the best
rem            one is kept, each compared with plain BIPN
rem            (BIPN\liked_author_search_results.csv, BIPN\liked_author_search_best.json)
rem   stage 5  cut-off search of the derived behavior liked_genre (the same with the
rem            title's genres): the cut-offs above 10, 20, ... 90 percent, each on all
rem            users; the best one is kept, each compared with plain BIPN
rem            (BIPN\liked_genre_search_results.csv, BIPN\liked_genre_search_best.json)
rem   stage 6  like + favorite: one run on all users, compared with plain BIPN
rem   stages 7 to 12  like + one status at a time (planning, current, paused, completed,
rem            repeating, dropped): one run each on all users, compared with plain BIPN.
rem            Each difference from plain BIPN is what that one behavior adds by itself.
rem            (BIPN\<name>_search_results.csv and BIPN\<name>_search_best.json for each)
rem
rem It asks once for the TRAIN, VALIDATION and TEST csv; all stages read those files
rem and are scored the same way (recall@20 and ndcg@20 on the rows with eval_like = 1, best
rem epoch by validation ndcg@20).
rem
rem The window shows only the results table (one row is added when a run has finished, in
rem the same columns for every model, so it scrolls like any window) and, on its last line,
rem what is running. Everything the models print, and the details of an error, go to a
rem log file in the logs folder; the window says which one.
rem
rem Safe to close and run again: everything that has finished is skipped.
rem To run one stage alone, use the start files in LightGCN\scripts and BIPN\scripts.
rem BIPN's settings, the sample share and the number of candidates are at the top of
rem BIPN\scripts\setup_and_train_anilist.bat.
rem To force a PyTorch build:  START.bat cpu   (or cu113, cu128)
setlocal
title AniList baselines
if not exist "%~dp0BIPN\scripts\setup_and_train_anilist.bat" goto fail_files
if not exist "%~dp0scripts\dashboard.py" goto fail_files
set "PYEXE="
set "DEV="
call "%~dp0BIPN\scripts\setup_and_train_anilist.bat" setup %*
if errorlevel 1 exit /b 1
if not defined PYEXE goto fail_files
"%PYEXE%" "%~dp0scripts\dashboard.py" --device %DEV%
set "CODE=%errorlevel%"
rem 0 = all stages finished, 3 = a stage failed; in both cases the screen has already waited
rem for a key. Anything else is an unexpected stop, so its message stays up.
if "%CODE%"=="0" exit /b 0
if "%CODE%"=="3" exit /b 1
goto failed

:fail_files
echo ERROR: a file that START.bat needs is missing. Keep START.bat at the top of the
echo repository, next to the BIPN, LightGCN and scripts folders.
goto failed

:failed
echo.
pause
exit /b 1
