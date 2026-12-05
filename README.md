!!!!!!\
double-click START.bat and select the train, validation and test .csv when it asks\
!!!!!!

## What START.bat runs

| stage | what | what it keeps |
|---|---|---|
| 1 | LightGCN grid search (20 combinations) | `LightGCN/results/`: best hyper-parameters, result, weights |
| 2 | cut-off search of the derived behavior `recently_read` | `BIPN/recently_read_search_results.csv`, `BIPN/recently_read_search_best.json` |
| 3 | cut-off search of the derived behavior `liked_author` | `BIPN/liked_author_search_results.csv`, `BIPN/liked_author_search_best.json` |
| 4 | cut-off search of the derived behavior `liked_genre` | `BIPN/liked_genre_search_results.csv`, `BIPN/liked_genre_search_best.json` |

Each search compares against plain BIPN ("like" as its only behavior) on the same users.
Plain BIPN on all users is trained once, in stage 2, and kept in
`BIPN/check_point/anilist_likes_result.json`; stages 3 and 4 reuse it.

All stages read the same three CSVs and are scored the same way: training likes are the
train rows with `scaled_like = 1`, the answers are the validation / test rows with
`eval_like = 1`, the measures are Recall@20 and NDCG@20, and the best epoch is chosen by
validation NDCG@20. The window shows only
the results table, one row per finished run, and on its last line what is running;
everything the models print goes to a log file in `logs/`.

To run one stage alone, use the start files in `LightGCN/scripts` and `BIPN/scripts`.
BIPN's settings are at the top of `BIPN/scripts/setup_and_train_anilist.bat`.

## How a new column is tested (the cut-off search)

A derived column is a behavior that is not in the CSVs but is worked out from the train
csv with one number, its cut-off. Every derived column is tested by
`BIPN/codes/column_search.py`, always against plain BIPN (likes only) on the same users,
by validation NDCG@20; test numbers are only reported.

The standard procedure (used for `recently_read`: the latest N percent of each user's rows
by `updated_at`, N = 10, 20, ... 90):

1. **Samples (about 3,500 users each, `SEARCH_SAMPLE=0.1`)**: plain BIPN and BIPN with the
   column + like at every cut-off, on 3 different samples of users (`SEARCH_REPEATS=3`).
   On each sample, a cut-off's gain is its validation NDCG@20 minus plain BIPN's on that
   same sample. The 3 cut-offs (`SEARCH_TOP=3`) with the best **mean gain** become the
   candidates. One small run is noisy, so the mean of three is used rather than one run or
   the best of three (the best of three mostly picks the luckiest run). The window and
   the results file also show `sd`, how much the gain varied between the samples: two
   cut-offs whose mean gains differ by less than that cannot really be told apart.
2. **All users (about 35,000)**: plain BIPN and the 3 candidates. The best one is kept.

A column that marks few rows skips the sample and runs each of its few cut-offs on all
users (`all_users` in `COLUMNS`). This is used for `liked_author`: a title gets it when the
user likes more than N percent of the *other* titles by one of its authors (N = 0, 20, 40,
50, 90). The title itself is left out, so its own like is not part of the behavior.

`liked_genre` is the same rule with the title's genres in place of its authors, at the
cut-offs N = 10, 20, ... 90, each on all users. Read its result with care: a user has many
titles in each of the 19 genres, so this share mostly follows how much the user likes
overall. Within one user, the rows of the better-liked genres are likes only slightly more
often than the others (11.9% against 11.0% in the train csv), so a gain from this column
is not proof that genre taste helps.

Yes / no behaviors have no cut-off (`flag` in `COLUMNS`): one run on all users each.
`favorite` and the six statuses (`planning`, `current`, `paused`, `completed`,
`repeating`, `dropped`) are set up this way; START.bat does not run them, but
`search_column.bat <name>` does. The note that came with the split says favorite is for
checking and not for training, so treat a favorite run as a check, not as a model to report.
Three limits when reading any difference from plain BIPN: a difference below about
0.002 NDCG@20 is within the noise of a single run; each behavior is tested alone, not in
combination; and the settings are the ones chosen for likes only.

To add a column:

1. `BIPN/data/AniList/data_process.py`: write a function that returns, for one user's
   train rows and a cut-off, the titles that get the behavior, and list it in `DERIVED`.
   Use the train csv only, and never let a row's own like decide the row's own behavior.
2. `BIPN/codes/column_search.py`: add the column and its cut-offs (in percent) to `COLUMNS`.
3. `BIPN/scripts`: `search_column.bat <column>` runs any column alone (or copy
   `search_recently_read.bat` and change `SEARCH_COLUMN` in the copy).
4. `scripts/dashboard.py`: add the column to `SEARCH_COLUMNS` so that START.bat runs it.

More columns have only their own start file in `BIPN/scripts` (START.bat does not run them):

| column | a title gets the behavior when | cut-offs | start file |
|---|---|---|---|
| `deep_read` | status is CURRENT, PAUSED or DROPPED, it has at least 20 chapters, and `progress / chapters` is at least N percent | 10 ... 90 percent, sample first | `search_deep_read.bat` |
| `high_progress` | `progress` is above 0 and its percentile rank among the user's own titles with `progress` above 0 is at least N percent | 10 ... 90 percent, sample first | `search_high_progress.bat` |
| `reread` | `repeat` is at least N and status is not PLANNING | 1, 2, 3, 4 (times, not percent), all users | `search_reread.bat` |
| `silent_drop` | status is CURRENT and the user has not touched the entry for at least N days, counted back from the user's latest `updated_at` over all of the user's train rows | 180 days only (the kept cut-off of a search of 8 cut-offs, see `docs/silent_drop_and_engaged_span.md`), all users, no plain BIPN run | `search_silent_drop.bat` |
| `engaged_span` | status is not PLANNING and at least N days lie between the day the entry was added (`created_at`) and its last edit (`updated_at`) | 17 days only (the kept cut-off of a search of 8 cut-offs, see `docs/silent_drop_and_engaged_span.md`), all users, no plain BIPN run | `search_engaged_span.bat` |
