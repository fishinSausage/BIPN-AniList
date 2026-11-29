@echo off
rem Runs the search of ONE derived column alone: plain BIPN and BIPN with that column + like,
rem compared by validation ndcg@20. Double-click and type the column, or give it on the
rem command line:   search_column.bat favorite
rem
rem Columns (COLUMNS in codes\column_search.py):
rem   recently_read, deep_read                 cut-offs on a sample of the users, then the best on all users
rem   liked_author, liked_genre, reread        every cut-off on all users
rem   favorite, planning, current, paused,
rem   completed, repeating, dropped            yes / no behaviors: one run on all users, no cut-off
rem
rem START.bat at the top of the repository runs most of them one after another.
rem Safe to close and run again: finished runs are skipped.
rem Kept in the BIPN folder: <column>_search_results.csv and <column>_search_best.json.
set "SEARCH_COLUMN=%~1"
if not defined SEARCH_COLUMN set /p "SEARCH_COLUMN=Column to search (for example favorite, planning, completed): "
if not defined SEARCH_COLUMN exit /b 1
call "%~dp0setup_and_train_anilist.bat" column %2 %3
