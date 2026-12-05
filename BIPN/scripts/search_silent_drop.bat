@echo off
rem BIPN with like + silent_drop at its kept cut-off (180 days). Double-click to run.
rem silent_drop is not a column of the CSVs: it is derived from the train csv. A title gets it when
rem its status is CURRENT and the user has not touched it for at least 180 days, counted back from
rem the user's latest updated_at over all of the user's train rows (still marked as reading, but
rem quietly left alone).
rem
rem This trains the kept cut-off once, on all users, with no plain BIPN run (compare with the
rem likes-only result). The cut-off was chosen by a search of 8 cut-offs (180 ... 1710 days):
rem see docs\silent_drop_and_engaged_span.md. The training settings are at the top of
rem setup_and_train_anilist.bat.
rem
rem Safe to close and run again: a finished run is skipped.
rem Kept in the BIPN folder: silent_drop_search_results.csv and silent_drop_search_best.json.
set "SEARCH_COLUMN=silent_drop"
call "%~dp0setup_and_train_anilist.bat" column %*
