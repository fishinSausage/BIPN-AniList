@echo off
rem BIPN with like + engaged_span at its kept cut-off (17 days). Double-click to run.
rem engaged_span is not a column of the CSVs: it is derived from the train csv. A title gets it when
rem its status is not PLANNING and at least 17 days lie between the day the entry was added
rem (created_at) and its last edit (updated_at): the user kept coming back to it.
rem
rem This trains the kept cut-off once, on all users, with no plain BIPN run (compare with the
rem likes-only result). The cut-off was chosen by a search of 8 cut-offs (1 ... 1080 days):
rem see docs\silent_drop_and_engaged_span.md. The training settings are at the top of
rem setup_and_train_anilist.bat.
rem
rem Safe to close and run again: a finished run is skipped.
rem Kept in the BIPN folder: engaged_span_search_results.csv and engaged_span_search_best.json.
set "SEARCH_COLUMN=engaged_span"
call "%~dp0setup_and_train_anilist.bat" column %*
