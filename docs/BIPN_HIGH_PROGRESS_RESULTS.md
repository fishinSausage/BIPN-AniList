# BIPN high_progress 결과

작성일: 2026-12-04 (Asia/Seoul)

## 1. 결과 (전체 사용자, @20)

비교 기준은 LightGCN(K=3, lambda=0.0001, `LightGCN/results/best_model.pth`)이다.
평가 방식은 같다(eval_like=1, 후보 = 전체 train 작품 − 해당 사용자의 train 작품).

| 모델 | best epoch | val recall | val ndcg | test recall | test ndcg |
|---|---|---|---|---|---|
| LightGCN (기준) | 575 | 0.3908 | 0.2424 | 0.3947 | 0.2455 |
| BIPN plain (like만) | 17 | 0.2960 | 0.1766 | 0.2987 | 0.1776 |
| BIPN + high_progress 10% | 11 | 0.3577 | 0.2181 | 0.3625 | 0.2197 |

high_progress 10%는 plain BIPN보다 test ndcg@20이 +0.0421 높지만, LightGCN보다는 −0.0258 낮다.

## 2. high_progress 정의

train csv에서 만든다. 한 사용자의 progress > 0인 작품들 안에서, 작품의 progress 백분위
(progress가 더 낮은 작품의 비율, 동점은 절반으로 셈)가 기준값 이상이면 high_progress다.
기준값 10%는 읽은 작품의 약 90%를, 90%는 약 10%를 표시한다.

## 3. 기준값 탐색

`codes/column_search.py` 방식으로 탐색했다(`scripts/search_high_progress.bat`).

1. 사용자 10% 샘플 3개(seed 2021, 2022, 2023)에서 10~90%를 학습하고, 같은 샘플의 plain과의
   val ndcg@20 차이를 평균했다. 평균 상위 3개(10, 20, 40%)를 후보로 삼았다.

| 기준값 | val ndcg (3개 평균) | plain 대비 | 표준편차 |
|---|---|---|---|
| plain | 0.1132 | – | – |
| 10% | 0.1737 | +0.0605 | 0.0035 |
| 20% | 0.1681 | +0.0549 | 0.0083 |
| 30% | 0.1622 | +0.0490 | 0.0071 |
| 40% | 0.1652 | +0.0520 | 0.0043 |
| 50% | 0.1565 | +0.0433 | 0.0236 |
| 60% | 0.1461 | +0.0329 | 0.0222 |
| 70% | 0.1336 | +0.0204 | 0.0230 |
| 80% | 0.1213 | +0.0081 | 0.0138 |
| 90% | 0.1176 | +0.0044 | 0.0130 |

2. 후보를 전체 사용자로 학습했다. val ndcg@20 기준 최종값은 **10%**다.

| 기준값 | best epoch | val recall | val ndcg | test recall | test ndcg |
|---|---|---|---|---|---|
| 10% | 11 | 0.3577 | 0.2181 | 0.3625 | 0.2197 |
| 20% | 14 | 0.3551 | 0.2147 | 0.3617 | 0.2175 |
| 40% | 13 | 0.3507 | 0.2089 | 0.3549 | 0.2124 |

샘플 평균 순위(10, 20, 40%)가 전체 사용자에서도 그대로였다.

## 4. 파일

- `BIPN/check_point/anilist_high_progress_10_ccb5c42026-12-02 16_26_50.pth`, `anilist_high_progress_10_ccb5c4_result.json`: high_progress 10%
- `BIPN/high_progress_search_results.csv`: 샘플 3개, 샘플 평균, 후보 전체 사용자 결과

학습 설정: lr 0.001, log_reg 0.3, reg_weight 0.001, batch 512, embedding 64, layers 2, patience 5.
plain BIPN은 `BIPN_PLAIN_DEEP_READ_RESULTS.md`의 plain과 같은 모델이다.
