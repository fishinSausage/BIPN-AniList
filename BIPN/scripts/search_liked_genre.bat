@echo off
rem Does a "liked_genre" behavior help BIPN, and which cut-off is best? Double-click to run.
rem liked_genre is not a column of the CSVs: it is derived from genres_json and scaled_like of
rem the train csv. A title gets it when the user likes more than the cut-off share of the
rem OTHER titles of one of its genres; the title itself is left out.
rem
rem It uses setup_and_train_anilist.bat for the setup and then runs codes\column_search.py:
rem plain BIPN and BIPN with liked_genre + like at the cut-offs above 10, 20, ... 90 percent,
rem each on all users (no sample step). The best one by validation ndcg@20 is kept.
rem Every run uses the same train, validation and test csv, the settings at the top of
rem setup_and_train_anilist.bat and the same evaluation as the LightGCN baseline.
rem
rem Note: a user has many titles per genre, so this share follows how much the user likes
rem overall more than which genres the user prefers. A gain is not proof of genre taste.
rem
rem Safe to close and run again: finished runs are skipped.
rem Kept in the BIPN folder: liked_genre_search_results.csv (every run) and
rem liked_genre_search_best.json (the cut-off that was kept).
set "SEARCH_COLUMN=liked_genre"
call "%~dp0setup_and_train_anilist.bat" column %*
