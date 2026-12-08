# BIPN: 9 behaviors + high_progress (10%), all users

Date: 2026-12-08 (Asia/Seoul). One training run (seed 2021).

The all9 baseline (`all9_full_b0.3_l2_0.001`, see `docs/UPLOADED_MODELS.md`) with one change: `high_progress`
at its best cut-off from the like + high_progress search (10%, see `docs/BIPN_AUX_BEHAVIOR_RESULTS.md`)
is added as a 10th behavior, just before `like`. Everything else is the all9 setting.

## Result

| model | val NDCG@20 | val Recall@20 | test NDCG@20 | test Recall@20 |
|---|---:|---:|---:|---:|
| **9 behaviors + high_progress 10%** (this run, best epoch 13) | **0.2210** | **0.3637** | **0.2239** | **0.3654** |
| 9 behaviors (all9 baseline, best epoch 10) | 0.2204 | 0.3619 | 0.2220 | 0.3636 |
| 9 behaviors + 5 derived (top5) | 0.2212 | - | 0.2220 | 0.3655 |
| 9 behaviors + engaged_span 17 days | 0.2201 | - | 0.2220 | 0.3649 |
| like + high_progress 10% | 0.2181 | 0.3577 | 0.2197 | 0.3625 |
| likes only | 0.1766 | 0.2960 | 0.1776 | 0.2987 |
| LightGCN (λ=1e-4, K=3) | 0.2424 | 0.3908 | 0.2455 | 0.3947 |

- **No measurable gain over the 9 behaviors alone**: +0.0006 val NDCG@20 (+0.0019 test), far below
  0.005, the gap the team treats as noise for a single run. The plateau agrees: mean val NDCG@20
  over epochs 7-16 is 0.2191 here and 0.2183 for all9.
- Almost all of the gain over likes only comes from the 9 behaviors themselves. high_progress at 10%
  marks about 90% of each user's read titles (3,095,158 rows), which overlaps the status behaviors.
- The 10% cut-off was chosen on like + high_progress, not on top of the 9 behaviors.

## Setting

Data: `AniList_split_scaled_like_20261128` train / validation / test csv, converted with
`data_process.py --behaviors all --extra high_progress --cutoff 0.1` (data key `ea8ffa95278b`).
34,775 users, 90,110 titles, 11,267,217 training rows per epoch (8,172,059 of the 9 behaviors
+ 3,095,158 high_progress). Validation and test answers are the same as all9's.

`--graph paper --reg lightgcn --reg_weight 0.001 --log_reg 0.3 --lr 0.001 --decay 0 --batch_size 1024
--epochs 500 --patience 10 --num_workers 4 --resume --save_minutes 30`; embedding 64, layers 2,
neg_count 4. Trained on a rented RTX 4090 (vast.ai): about 98 minutes per epoch, 23 epochs.

## Validation NDCG@20 per epoch

| epoch | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | **13** | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val | 0.1988 | 0.2147 | 0.2181 | 0.2161 | 0.2171 | 0.2202 | 0.2183 | 0.2206 | 0.2209 | 0.2185 | 0.2176 | **0.2210** | 0.2194 | 0.2175 | 0.2168 | 0.2180 | 0.2189 | 0.2188 | 0.2136 | 0.2183 | 0.2181 | 0.2123 |
| test | 0.2005 | 0.2166 | 0.2202 | 0.2173 | 0.2209 | 0.2221 | 0.2212 | 0.2229 | 0.2242 | 0.2223 | 0.2200 | **0.2239** | 0.2215 | 0.2200 | 0.2199 | 0.2214 | 0.2191 | 0.2217 | 0.2169 | 0.2207 | 0.2227 | 0.2146 |

Epoch 1 has no score: the cloud machine's numpy no longer has `np.float`, which `codes/metrics.py`
used, so evaluation returned nothing. The run was stopped during epoch 2, `metrics.py` was fixed
(`np.float` -> `float`, `np.bool` -> `bool`; same numbers, checked on a small run) and training went
on from its last save. Epoch 1 cannot be the best epoch, so the result is not affected.

## Files

| file | content |
|---|---|
| `BIPN/check_point/all9hp_full_b0.3_l2_0.0012026-12-05 12_58_03.pth` | weights of the best epoch (13) |
| `BIPN/check_point/all9hp_full_b0.3_l2_0.001_result.json` | best epoch, validation and test @20 |
| `BIPN/log/all9hp_full_b0.3_l2_0.001/*.log` | settings and per-epoch values (10_33_26: epoch 1; 12_58_03: epochs 2-23 after the fix) |
| `BIPN/scripts/run_all9_hp_cloud.sh` | the start script used on the rented GPU (`start`, `status`, `stop`) |

To score the saved model again, use the same behaviors (data converted as above) and `--graph paper`.
