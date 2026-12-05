# silent_drop and engaged_span: two derived behaviors for BIPN

Two new auxiliary behaviors, each trained as **like + one behavior** on BIPN. Both are worked
out from the train csv only (`AniList_split_scaled_like_20261128/train.csv`). Neither looks at a
score, so a row's own like never decides its own behavior.

| column | kept cut-off | test NDCG@20 | test Recall@20 |
|---|---|---|---|
| likes only (control) | - | 0.1776 | 0.2987 |
| `silent_drop` | idle >= 180 days | 0.1944 (**+9.5%**) | 0.3197 (**+7.0%**) |
| `engaged_span` | span >= 17 days | 0.2100 (**+18.2%**) | 0.3465 (**+16.0%**) |

The control is the teammate's plain BIPN with likes only (validation NDCG@20 0.1766, Recall@20
0.2960), on the same three CSVs.

---

## 1. silent_drop: "still marked as reading, but quietly left alone"

### How a row gets it

A train row is `silent_drop` at cut-off **N days** when all of these hold:

1. `status` is `CURRENT`
2. the row has an `updated_at`
3. idle days >= N, where

```
latest    = the user's largest updated_at over ALL of the user's train rows
idle days = (latest - updated_at of this row) / 86400
```

Idle time is counted back from **the user's own latest edit**, not from the day the data was
collected. That way a user who left AniList altogether does not get every CURRENT title marked:
the behavior means "the user kept using the list, but left this title alone".

Columns used: `status`, `updated_at`.

### Why it might help

For CURRENT rows, the like rate falls steadily the longer a title has been left alone:

| idle days | CURRENT rows | like rate |
|---|---|---|
| 0-30 | 200,284 | 17.5% |
| 30-180 | 201,214 | 14.1% |
| 180-365 | 158,998 | 12.4% |
| 365-730 | 226,719 | 11.7% |
| 730-1460 | 290,009 | 10.0% |
| 1460+ | 175,868 | 7.6% |

(All train rows: 10.9% likes.)

### How the cut-offs were chosen

1. **Floor**: only rows idle for **180 days or more** (about half a year) can get the behavior.
   That leaves 851,594 CURRENT rows of 21,699 users.
2. **Equal-count (quantile) binning**: sort those rows from most to least idle and cut them into
   **8 groups with the same number of rows** (about 106,450 each). Each group's lower edge is a
   cut-off, rounded to a clean number. A lower cut-off adds one more group.

| cut-off | exact edge (days) | rounded | rows in group | cumulative rows | cumulative users | like rate of group |
|---|---|---|---|---|---|---|
| 1 | 1710.6 | **1710** | 106,449 | 106,449 | 4,086 | 7.2% |
| 2 | 1337.5 | **1340** | 106,449 | 212,898 | 7,057 | 8.6% |
| 3 | 1054.4 | **1050** | 106,449 | 319,347 | 9,667 | 9.5% |
| 4 | 812.5 | **810** | 106,460 | 425,807 | 12,292 | 10.6% |
| 5 | 605.3 | **610** | 106,469 | 532,276 | 14,805 | 11.1% |
| 6 | 442.2 | **440** | 106,419 | 638,695 | 17,092 | 11.4% |
| 7 | 299.1 | **300** | 106,449 | 745,144 | 19,506 | 12.0% |
| 8 | 180.0 | **180** | 106,450 | 851,594 | 21,699 | 12.7% |

Row counts are at the exact edges; rounding moves them slightly (checked on the real csv:
>= 180 marks 851,594 rows, >= 1710 marks 106,578).

### Results

Step 1, every cut-off on 3 different 10% user samples (validation NDCG@20, mean of the 3):

| cut-off | mean | sd | |
|---|---|---|---|
| >= 180 | 0.1336 | 0.0057 | candidate |
| >= 440 | 0.1318 | 0.0098 | candidate |
| >= 1340 | 0.1208 | 0.0074 | candidate |
| >= 300 | 0.1205 | 0.0168 | |
| >= 610 | 0.1190 | 0.0167 | |
| >= 810 | 0.1148 | 0.0093 | |
| >= 1050 | 0.1142 | 0.0056 | |
| >= 1710 | 0.1083 | 0.0037 | |

Step 2, the 3 candidates on all users:

| cut-off | val NDCG@20 | val Recall@20 | test NDCG@20 | test Recall@20 |
|---|---|---|---|---|
| **>= 180 (kept)** | **0.1927** | **0.3190** | **0.1944** | **0.3197** |
| >= 1340 | 0.1870 | 0.3091 | 0.1894 | 0.3133 |
| >= 440 | 0.1789 | 0.3050 | 0.1809 | 0.3057 |

---

## 2. engaged_span: "the user kept coming back to this entry"

### How a row gets it

A train row is `engaged_span` at cut-off **N days** when all of these hold:

1. `status` is not `PLANNING` (the user actually started it)
2. the row has both a `created_at` and an `updated_at`
3. span >= N, where

```
span = (updated_at - created_at) / 86400
```

`created_at` is when the entry was added to the list; `updated_at` is its last edit. A long span
means the user kept editing the entry (progress, status, score...) over a long time.

Columns used: `status`, `created_at`, `updated_at`.

### Why it might help

For read rows (not PLANNING), the like rate grows with the span:

| span (days) | rows | like rate |
|---|---|---|
| 0-1 (same day) | 1,297,074 | 12.9% |
| 1-7 | 118,025 | 15.6% |
| 7-30 | 140,232 | 14.8% |
| 30-180 | 364,298 | 14.9% |
| 180-365 | 257,250 | 16.5% |
| 365-1095 | 464,320 | 19.2% |
| 1095+ | 186,278 | 23.4% |

**Leak check.** Giving a score also changes `updated_at`, so a long span could just mean "the
user scored it later" (and only scored rows can be likes). Checked on the train csv: the share of
scored rows barely grows with the span (54% to 63%), while the like rate *among scored rows*
grows from 24% to 37%. So the span mostly measures engagement, not the act of scoring.

### How the cut-offs were chosen

1. **Floor**: only rows with a span of **1 day or more**. The 1.3M same-day rows are mostly
   entries logged once and never touched again. That leaves 1,530,403 rows of 27,512 users.
2. **Equal-count (quantile) binning**: sort from the longest span down and cut into **8 groups
   with the same number of rows** (about 191,300 each); round each group's lower edge.

| cut-off | exact edge (days) | rounded | rows in group* | cumulative rows* | cumulative users* | like rate of group |
|---|---|---|---|---|---|---|
| 1 | 1080.7 | **1080** | 191,563 | 191,563 | 11,838 | 23.3% |
| 2 | 685.3 | **690** | 187,684 | 379,247 | 16,213 | 20.3% |
| 3 | 440.2 | **440** | 194,898 | 574,145 | 19,279 | 18.6% |
| 4 | 273.4 | **270** | 195,985 | 770,130 | 21,780 | 17.3% |
| 5 | 152.9 | **150** | 191,709 | 961,839 | 23,597 | 16.0% |
| 6 | 68.0 | **70** | 180,215 | 1,142,054 | 25,134 | 14.9% |
| 7 | 16.7 | **17** | 195,243 | 1,337,297 | 26,466 | 14.5% |
| 8 | 1.0 | **1** | 193,106 | 1,530,403 | 27,512 | 15.5% |

\* at the rounded edges (checked on the real csv: >= 1 marks 1,530,403 rows, >= 1080 marks 191,563).

### Results

Step 1, every cut-off on 3 different 10% user samples (validation NDCG@20, mean of the 3):

| cut-off | mean | sd | |
|---|---|---|---|
| >= 1 | 0.1567 | 0.0037 | candidate |
| >= 17 | 0.1516 | 0.0112 | candidate |
| >= 70 | 0.1494 | 0.0079 | candidate |
| >= 150 | 0.1258 | 0.0189 | |
| >= 440 | 0.1229 | 0.0170 | |
| >= 270 | 0.1139 | 0.0023 | |
| >= 1080 | 0.1134 | 0.0030 | |
| >= 690 | 0.1094 | 0.0054 | |

Step 2, the 3 candidates on all users:

| cut-off | val NDCG@20 | val Recall@20 | test NDCG@20 | test Recall@20 |
|---|---|---|---|---|
| **>= 17 (kept)** | **0.2068** | **0.3436** | **0.2100** | **0.3465** |
| >= 70 | 0.2011 | 0.3320 | 0.2028 | 0.3363 |
| >= 1 | 0.1987 | 0.3301 | 0.2022 | 0.3361 |

---

## 3. The search procedure (same for both)

1. **Step 1, samples**: every cut-off is trained on **3 different 10% samples of the users**
   (seeds 2021, 2022, 2023; about 3,500 users each). One small run is noisy, so each cut-off is
   ranked by its **mean** validation NDCG@20 over the 3 samples (not the best of the 3, which
   would mostly reward a lucky run). `sd` shows how much the 3 samples disagreed.
2. **Step 2, all users** (34,775 users): the **3 best cut-offs** by that mean are trained on all
   users. The one with the best validation NDCG@20 is kept.
3. **Test numbers are only reported**, never used to choose.
4. **No plain BIPN run** inside the search: the control is the teammate's likes-only result.

Training and scoring are the same as every other run: train on `scaled_like = 1`; answers are the
validation / test rows with `eval_like = 1`; titles the user already has a train row for are left
out of the ranking; the best epoch is chosen by validation NDCG@20.

## 4. How to run it

- Double-click `BIPN/scripts/search_silent_drop.bat` or `BIPN/scripts/search_engaged_span.bat`.
  It asks for the train / validation / test csv and trains the **kept cut-off only** (180 days /
  17 days) once on all users, with no plain BIPN run. It writes
  `BIPN/<column>_search_results.csv` and `BIPN/<column>_search_best.json`.
- Code: the behavior functions `silent_drop` and `engaged_span` in
  `BIPN/data/AniList/data_process.py`; the cut-off in `COLUMNS` of `BIPN/codes/column_search.py`.
- To repeat the whole search, put the 8 cut-offs back in `COLUMNS` and remove `all_users`:
  `[180, 300, 440, 610, 810, 1050, 1340, 1710]` for silent_drop and
  `[1, 17, 70, 150, 270, 440, 690, 1080]` for engaged_span. The search then runs every cut-off on
  3 samples of 10% of the users and the best 3 on all users, as described above.
- One conversion by hand (from `BIPN/data/AniList`):

```
python data_process.py --behaviors like --extra engaged_span --cutoff 17 --out ../AniList_engaged_span_17
python data_process.py --behaviors like --extra silent_drop --cutoff 180 --out ../AniList_silent_drop_180
```

## 5. Things to keep in mind

- **One training run per number.** A difference below about 0.002 NDCG@20 (about 1%) is within
  noise; these gains are much larger.
- **The control was trained on a different PC.** Same CSVs; if its settings differed, part of the
  gain could come from that.
- **The three engaged_span candidates are close** (0.1987-0.2068). "engaged_span helps" is much
  surer than "17 days is the best cut-off".
- **Size is part of the story, not all of it.** silent_drop >= 180 marks 851,594 rows, more than
  all likes (643,843), and it scored best. But >= 1340 (about 213k rows) beat >= 440 (about 639k
  rows), so the behavior itself matters too. A run with plain `current` (every CURRENT row) as the
  behavior would separate the two.
- **No cold start.** Like every BIPN / LightGCN model, it only scores users it was trained on.
  Every user in this split has at least about 10 list entries.
