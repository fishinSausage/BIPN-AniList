# BIPN like-only + one derived column: results table

Written 2026-12-10 (Asia/Seoul).

Each BIPN row is like-only BIPN plus **one** derived column, trained on all users (34,775).
The cut-off of each column was chosen by validation NDCG@20; test numbers are only reported.
"vs BIPN like-only" is the relative change from BIPN like-only (test NDCG@20 0.1776, Recall@20 0.2987).
Every number is a single training run.

| # | Model / column | Cut-off kept | test NDCG@20 | vs BIPN like-only | test Recall@20 | vs BIPN like-only |
|---|---|---|---|---|---|---|
| – | LightGCN λ=1e-4, K=3 (chosen by validation, comparison baseline in `UPLOADED_MODELS.md`) | – | 0.2455 | +38.2% | 0.3947 | +32.1% |
| – | LightGCN λ=1e-3, K=3 (the LightGCN on the slide) | – | 0.1996 | +12.4% | 0.3282 | +9.9% |
| – | **BIPN like-only** | – | 0.1776 | – | 0.2987 | – |
| 1 | deep_read | 10% | 0.1878 | **+5.7%** | 0.3173 | +6.2% |
| 2 | reread_2plus | ≥2 rereads | 0.1748 | **−1.6%** (no effect) | 0.2908 | −2.6% |
| 4 | liked_author | >0% | 0.1862 | **+4.8%** | 0.3114 | +4.3% |
| 5 | liked_genre | >30% | 0.1935 | **+9.0%** | 0.3248 | +8.7% |
| 6 | binge_read | ≥6 chapters/day | 0.1835 | **+3.3%** | 0.3046 | +2.0% |
| 7 | scaled_dislike | rating percentile ≤2% | 0.1819 | **+2.4%** | 0.3006 | +0.6% |
| 8 | silent_drop | idle ≥180 days | 0.1944 | **+9.5%** | 0.3197 | +7.0% |
| 9 | engaged_span | ≥17 days | 0.2100 | **+18.2%** | 0.3465 | +16.0% |
| 10 | high_progress | 10% (marks the top ~90% of the user's read titles by progress) | 0.2197 | **+23.7%** | 0.3625 | +21.4% |

The numbering follows the team's column list; #3 (recently_updated / `recently_read`) has no
real-data result and is left out.

## Reading the table

- **Clear gains:** high_progress, engaged_span, silent_drop, liked_genre. Retraining the same
  like-only setup moved NDCG@20 by about 0.008 (about 4.5%), and these are well beyond that.
- **Small gains, within noise:** deep_read, liked_author, binge_read, scaled_dislike (+2–6%).
- **reread:** below like-only at every cut-off tried (1–4 rereads); the best, 4 rereads, was −0.8%.
- **Against LightGCN:** engaged_span and high_progress beat the λ=1e-3 LightGCN on the slide.
  No column reaches the λ=1e-4 LightGCN that was chosen by validation.

## Sources

| Rows | Where |
|---|---|
| LightGCN | `docs/UPLOADED_MODELS.md` §3.2, `LightGCN/results/grid_results.csv` |
| BIPN like-only, deep_read, reread, high_progress | `docs/BIPN_AUX_BEHAVIOR_RESULTS.md`, `BIPN/reread_search_results.csv` |
| silent_drop, engaged_span | `docs/silent_drop_and_engaged_span.md` |
| liked_author, liked_genre | `BIPN_LIKED_AUTHOR_GENRE_RESULTS.md` (team doc, not in this repo) |
| binge_read, scaled_dislike | `binge_read_search_*.csv/json`, `scaled_dislike_search_*.csv/json`, `scaled_dislike_fine_search_*.csv/json` on the PC that ran them (not in this repo) |
