# BIPN plain · deep_read 결과

작성일: 2026-11-29 (Asia/Seoul)

## 1. 결과 (전체 사용자, @20)

비교 기준은 LightGCN(K=3, lambda=0.0001, `LightGCN/results/best_model.pth`)이다.
평가 방식은 같다(eval_like=1, 후보 = 전체 train 작품 − 해당 사용자의 train 작품).

| 모델 | best epoch | val recall | val ndcg | test recall | test ndcg |
|---|---|---|---|---|---|
| LightGCN (기준) | 575 | 0.3908 | 0.2424 | 0.3947 | 0.2455 |
| BIPN plain (like만) | 17 | 0.2960 | 0.1766 | 0.2987 | 0.1776 |
| BIPN + deep_read 10% | 12 | 0.3121 | 0.1870 | 0.3173 | 0.1878 |

deep_read 10%는 plain BIPN보다 test ndcg@20이 +0.0102 높지만, LightGCN보다는 −0.0577 낮다.

## 2. deep_read 기준값 탐색

`codes/column_search.py`(43b5d87) 방식으로 탐색했다.

1. 사용자 10% 샘플 3개(seed 2021, 2022, 2023)에서 10~90%를 학습하고, 같은 샘플의 plain과의
   val ndcg@20 차이를 평균했다. 평균 상위 3개(10, 70, 80%)에 50%를 더해 후보로 삼았다.
2. 후보를 전체 사용자로 학습했다. val ndcg@20 기준 최종값은 **10%**다.

| 기준값 | best epoch | val recall | val ndcg | test recall | test ndcg |
|---|---|---|---|---|---|
| 10% | 12 | 0.3121 | 0.1870 | 0.3173 | 0.1878 |
| 50% | 15 | 0.3090 | 0.1838 | 0.3126 | 0.1850 |
| 70% | 24 | 0.3079 | 0.1828 | 0.3096 | 0.1835 |
| 80% | 18 | 0.2959 | 0.1759 | 0.2985 | 0.1780 |

샘플 평균 1위(10%)가 전체 사용자에서도 1위였다.

## 3. 파일

- `BIPN/check_point/anilist_likes2026-11-28 23_11_46.pth`, `anilist_likes_result.json`: plain BIPN
- `BIPN/check_point/anilist_deep_read_10_09b5162026-11-29 05_23_40.pth`, `anilist_deep_read_10_09b516_result.json`: deep_read 10%
- `BIPN/deep_read_search_results.csv`: seed 2021 샘플 탐색
- `BIPN/deep_read_sample_repeats.csv`: seed 2022, 2023 샘플 탐색
- `BIPN/deep_read_all_users_candidates.csv`: 후보 전체 사용자 결과

학습 설정: lr 0.001, log_reg 0.3, reg_weight 0.001, batch 512, embedding 64, layers 2.
