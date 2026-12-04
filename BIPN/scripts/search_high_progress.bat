@echo off
rem Does a "high_progress" behavior help BIPN, and which cut-off is best? Double-click to run.
rem high_progress is not a column of the CSVs: it is derived from the train csv. Among a user's
rem titles with progress > 0, a title is high_progress when its percentile rank by progress
rem (share of these titles with less progress, ties counted half) is at least the cut-off.
rem
rem Same procedure as search_recently_read.bat (codes\column_search.py):
rem   step 1  on SEARCH_REPEATS different samples of the users (SEARCH_SAMPLE): plain BIPN
rem           and BIPN with high_progress + like at 10, 20, ... 90 percent.
rem           The SEARCH_TOP cut-offs with the best mean gain become the candidates.
rem   step 2  on all users: plain BIPN and the candidates. The best one is kept.
rem The cut-offs are compared by validation ndcg@20. SEARCH_SAMPLE, SEARCH_REPEATS, SEARCH_TOP and the
rem training settings are at the top of setup_and_train_anilist.bat.
rem
rem Safe to close and run again: finished runs are skipped.
rem Kept in the BIPN folder: high_progress_search_results.csv and high_progress_search_best.json.
set "SEARCH_COLUMN=high_progress"
call "%~dp0setup_and_train_anilist.bat" column %*
