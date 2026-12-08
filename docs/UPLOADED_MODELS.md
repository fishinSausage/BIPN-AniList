# 업로드한 학습 모델 정리 (LightGCN 전체 조합 + BIPN 최종 모델)

작성일: 2026-12-08 (Asia/Seoul)

저장소에 올린 학습 결과 파일이 무엇이고 어디에 있는지 정리한 문서다.
올린 것은 두 묶음이다.

1. **LightGCN**: 탐색한 조합 전부(성능이 가장 낮은 것부터 가장 높은 것까지)의 지표와 가중치, 탐색 로그.
2. **BIPN 최종 모델**: 행동 9개 모델과, 거기에 파생 행동 5개를 더한 모델(전체 사용자 학습).
   2026-12-08에 행동 9개 + engaged_span 17일 하나만 더한 모델도 추가했다.
   2026-12-08에 행동 9개 + high_progress 10% 하나만 더한 모델도 추가했다.
   2026-12-08에 행동 9개 + 파생 3개(high_progress 10%, engaged_span 17일, silent_drop 180일) 모델도 추가했다.

모든 수치는 설정마다 한 번 학습한 단일 실행 결과다.

## 1. 한눈에 보기

test NDCG@20이 높은 순서다. 아홉 모델 모두 같은 사용자·작품·정답으로 채점했다(2절).

| 모델 | 가중치 파일 | test NDCG@20 | test Recall@20 | val NDCG@20 |
|---|---|---:|---:|---:|
| **LightGCN λ=1e-4, K=3** (비교 기준) | `LightGCN/results/runs/lambda0.0001_layers3.pth` | **0.2455** | **0.3947** | **0.2424** |
| LightGCN λ=1e-5, K=3 | `LightGCN/results/runs/lambda1e-05_layers3.pth` | 0.2402 | 0.3785 | 0.2371 |
| BIPN 9개 + high_progress 10% | `BIPN/check_point/all9hp_full_b0.3_l2_0.0012026-12-05 12_58_03.pth` | 0.2239 | 0.3654 | 0.2210 |
| BIPN 9개 + 파생 3개 | `BIPN/check_point/all9_top3_full_b0.3_l2_0.0012026-12-06 13_51_54.pth` | 0.2223 | 0.3669 | 0.2202 |
| BIPN 9개 행동 | `BIPN/check_point/all9_full_b0.3_l2_0.0012026-12-02 22_32_00.pth` | 0.2220 | 0.3636 | 0.2204 |
| BIPN 9개 + 파생 5개 | `BIPN/check_point/all9_top5_full_b0.3_l2_0.0012026-12-07 11_43_15.pth` | 0.2220 | 0.3655 | 0.2212 |
| BIPN 9개 + engaged_span 17일 | `BIPN/check_point/all9span17_full_b0.3_l2_0.0012026-12-05 19_40_46.pth` | 0.2220 | 0.3649 | 0.2201 |
| LightGCN λ=1e-6, K=1 | 없음 (지표만 있음) | 0.2184 | 0.3551 | 0.2162 |
| LightGCN λ=1e-3, K=3 | `LightGCN/results/runs/lambda0.001_layers3.pth` | 0.1996 | 0.3282 | 0.1964 |

- **LightGCN의 비교 기준은 λ=1e-4, K=3이다.** validation NDCG@20으로 고른 조합이고, 논문의 기본값이기도 하다.
  나머지 LightGCN 조합은 탐색 과정에서 나온 것으로, λ에 따라 성능이 얼마나 달라지는지 보여 주는 참고 자료다.
- BIPN 세 모델은 서로 구분되지 않는다(5절). 9개 + high_progress 10%도 9개 행동과 구분되지 않는다(차이 0.005 미만, `docs/BIPN_ALL9_HIGH_PROGRESS_RESULTS.md`).

## 2. 공통 조건

| 항목 | 값 |
|---|---|
| 데이터 | `train.csv`, `validation.csv`, `test.csv` (사용자·작품 쌍 70 / 15 / 15 분할) |
| 사용자 / 작품 | 34,775 / 90,110 |
| 학습 like | train의 `scaled_like = 1`인 643,843쌍 |
| 정답 | validation / test의 `eval_like = 1`인 쌍 |
| 채점 사용자 | validation 22,946명(정답 88,758개), test 22,978명(정답 89,089개) |
| 추천 후보 | train에 나오는 모든 작품. 사용자마다 train에 행이 있는 작품은 뺀다 |
| 모델·epoch 선택 | validation NDCG@20. test는 기록만 한다 |

@20 지표는 학습 때 저장된 값이다. @10과 Hit 지표는 저장된 가중치를 같은 규칙으로 다시 채점한 값이다
(재학습 없음, 2026-12-04와 2026-12-08). 다시 채점한 @20 값은 저장된 값과 0.00005 이내로 같았다.

## 3. LightGCN

### 3.1 파일

모두 `LightGCN/results/` 아래에 있다.

| 파일 | 크기 | 내용 |
|---|---:|---|
| `runs/lambda0.001_layers3.pth` | 65 MB | λ=1e-3, K=3의 best epoch 임베딩 |
| `runs/lambda0.001_layers3.json` | 1 KB | 위 실행의 지표와 학습 시간 |
| `runs/lambda1e-05_layers3.pth` | 65 MB | λ=1e-5, K=3의 best epoch 임베딩 |
| `runs/lambda1e-05_layers3.json` | 1 KB | 위 실행의 지표와 학습 시간 |
| `runs/lambda0.0001_layers3.pth` | 65 MB | λ=1e-4, K=3의 best epoch 임베딩. `best_model.pth`와 내용이 같다 |
| `runs/lambda0.0001_layers3.json` | 1 KB | 위 실행의 지표와 학습 시간 |
| `runs/lambda1e-06_layers1.json` | 1 KB | λ=1e-6, K=1의 지표. 가중치는 없다(3.4절) |
| `best_model.pth` | 65 MB | 선택된 모델(λ=1e-4, K=3). 이전 커밋에서 이미 올라가 있었다 |
| `best_result.json` | 1 KB | 선택된 조합, 지표, 고정 설정, 탐색 범위, 데이터 크기 |
| `grid_results.csv` | 1 KB | 탐색한 3개 조합(K=3)의 순위표 |
| `search.json` | 1 KB | 이 결과 폴더가 쓴 데이터 키와 학습 설정 |
| `log.txt` | 54 KB | 탐색 중 화면에 나온 내용 전체. 조합별 5 epoch 단위 validation 값이 있다 |

`best_result.json`의 `files`와 `log.txt` 끝부분에 있는 경로는 학습한 PC의 경로다. 다른 PC에서는 맞지 않는다.

### 3.2 결과 (성능이 낮은 것부터)

| λ | K | best epoch / 돌린 epoch | 학습 시간 | val Recall@20 | val NDCG@20 | test Recall@20 | test NDCG@20 | 가중치 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1e-3 | 3 | 310 / 360 | 36분 | 0.3231 | 0.1964 | 0.3282 | 0.1996 | 있음 |
| 1e-6 | 1 | 105 / 155 | 7분 | 0.3487 | 0.2162 | 0.3551 | 0.2184 | 없음 |
| 1e-5 | 3 | 435 / 485 | 50분 | 0.3757 | 0.2371 | 0.3785 | 0.2402 | 있음 |
| **1e-4** | 3 | 575 / 625 | 63분 | **0.3908** | **0.2424** | **0.3947** | **0.2455** | 있음 |

가중치가 있는 세 조합의 test @10·Hit 지표다.

| λ | K | Recall@10 | NDCG@10 | Hit@10 | Hit@20 |
|---|---:|---:|---:|---:|---:|
| 1e-3 | 3 | 0.2348 | 0.1704 | 0.4542 | 0.5759 |
| 1e-5 | 3 | 0.2811 | 0.2096 | 0.5240 | 0.6361 |
| **1e-4** | 3 | **0.2900** | **0.2126** | **0.5403** | **0.6585** |

### 3.3 학습 설정

λ와 K만 바꾸고 나머지는 고정했다. 코드는 `LightGCN/lightgcn.py`, 탐색은 `LightGCN/grid_search.py`.

| 항목 | 값 |
|---|---|
| 임베딩 차원 | 64 |
| 최적화 | Adam, 학습률 0.001 |
| 배치 크기 | 1024 |
| 최대 epoch | 1000 |
| 조기 종료 | validation NDCG@20이 50 epoch 동안 오르지 않으면 종료 (5 epoch마다 검증) |
| seed | 2020 |
| 탐색 범위 (`focused`) | λ = 1e-5, 1e-4, 1e-3, K = 3 |

탐색 범위를 이렇게 줄인 근거는 `docs/LIGHTGCN_SEARCH_RATIONALE.md`에 있다.

### 3.4 표에서 주의할 조합

- **λ=1e-6, K=1**은 탐색 범위를 줄이기 전, 20개 조합 탐색을 돌리던 때의 결과다. 당시 코드는 최고 조합의
  가중치만 남겼기 때문에 이 조합은 지표 JSON만 있다. 그래서 @10·Hit 지표도 없다.
- **λ=1e-6, K=2**는 같은 20개 조합 탐색 중 230 epoch에서 중단됐다. 결과 파일은 없고 `log.txt`에만 남아 있다.
  중단 시점까지의 최고 validation NDCG@20은 0.2292(epoch 210)였고 test 기록은 없다.
- λ와 K를 함께 바꾼 조합이 섞여 있으므로, 이 표만으로 K의 효과를 따로 말할 수는 없다.

### 3.5 `.pth` 안의 내용과 불러오는 법

`runs/*.pth`와 `best_model.pth`는 모두 같은 형식의 dict다.

| 키 | 크기 | 내용 |
|---|---|---|
| `user_embedding` | 34,775 × 64 | 0층 사용자 임베딩 (학습되는 파라미터) |
| `item_embedding` | 90,110 × 64 | 0층 작품 임베딩 |
| `user_final` | 34,775 × 64 | 층 평균을 낸 최종 사용자 임베딩. 점수 계산에 쓴다 |
| `item_final` | 90,110 × 64 | 최종 작품 임베딩 |
| `layers`, `lambda` | 숫자 | 이 실행의 K와 λ |
| `user_ids`, `item_ids` | 34,775 / 90,110 | 행 번호 → AniList 사용자 id / 작품 id |

점수는 최종 임베딩의 내적이다. 저장소 최상위 폴더에서 실행한다.

```python
import torch

state = torch.load('LightGCN/results/runs/lambda0.0001_layers3.pth', map_location='cpu', weights_only=True)
user = 0                                                    # 사용자 행 번호, 0 .. 34774
scores = state['user_final'][user] @ state['item_final'].T  # 작품 90,110개의 점수
top20 = state['item_ids'][scores.topk(20).indices]          # 점수 상위 20개의 AniList 작품 id
```

위 코드는 사용자가 train에서 이미 본 작품을 빼지 않는다. 평가와 같은 추천을 얻으려면 그 작품들의 점수를
먼저 `-inf`로 바꿔야 한다(`LightGCN/lightgcn.py`의 `Evaluator` 참고).

## 4. BIPN 최종 모델

### 4.1 파일

| 파일 | 크기 | 내용 |
|---|---:|---|
| `BIPN/check_point/all9_full_b0.3_l2_0.0012026-12-02 22_32_00.pth` | 32 MB | 행동 9개 모델의 best epoch 가중치 |
| `BIPN/check_point/all9_full_b0.3_l2_0.001_result.json` | 1 KB | 위 모델의 설정과 지표 |
| `BIPN/log/all9_full_b0.3_l2_0.001/anilist_all_enb_64_2026-12-02 22_32_00.log` | 10 KB | 실행 인자 전체(`Namespace(...)`)와 epoch별 validation / test 값 |
| `BIPN/check_point/all9_top5_full_b0.3_l2_0.0012026-12-07 11_43_15.pth` | 32 MB | 행동 9개 + 파생 5개 모델의 best epoch 가중치 |
| `BIPN/check_point/all9_top5_full_b0.3_l2_0.001_result.json` | 1 KB | 위 모델의 설정과 지표 |
| `BIPN/log/all9_top5_full_b0.3_l2_0.001/anilist_all_top5_enb_64_2026-12-06 14_20_28.log` | 4 KB | epoch 1~6 로그 (중간에 멈춘 첫 실행) |
| `BIPN/log/all9_top5_full_b0.3_l2_0.001/anilist_all_top5_enb_64_2026-12-07 11_43_15.log` | 6 KB | epoch 7~15 로그 (이어서 돌린 실행) |
| `BIPN/check_point/all9span17_full_b0.3_l2_0.0012026-12-05 19_40_46.pth` | 32 MB | 행동 9개 + engaged_span 17일 모델의 best epoch 가중치 |
| `BIPN/check_point/all9span17_full_b0.3_l2_0.001_result.json` | 1 KB | 위 모델의 설정과 지표 |
| `BIPN/log/all9span17_full_b0.3_l2_0.001/anilist_all_span_enb_64_2026-12-05 19_40_46.log` | 10 KB | 실행 인자 전체와 epoch 1~21의 validation / test 값 (한 번에 끝까지 돈 실행) |
| `BIPN/check_point/all9_top3_full_b0.3_l2_0.0012026-12-06 13_51_54.pth` | 32 MB | 행동 9개 + 파생 3개 모델의 best epoch 가중치 |
| `BIPN/check_point/all9_top3_full_b0.3_l2_0.001_result.json` | 1 KB | 위 모델의 설정과 지표 |
| `BIPN/log/all9_top3_full_b0.3_l2_0.001/anilist_all_top3_enb_64_2026-12-05 17_29_24.log` | 10 KB | epoch 1~8 로그 (PC 재부팅으로 멈춘 첫 실행) |
| `BIPN/log/all9_top3_full_b0.3_l2_0.001/anilist_all_top3_enb_64_2026-12-06 10_50_48.log` | 2 KB | epoch 9 도중에 다시 재부팅으로 멈춘 실행 (끝난 epoch 없음) |
| `BIPN/log/all9_top3_full_b0.3_l2_0.001/anilist_all_top3_enb_64_2026-12-06 13_51_54.log` | 5 KB | epoch 9~16 로그 (이어서 끝까지 돈 실행) |

로그를 함께 올린 이유: `_result.json`에는 `--graph`, `--reg` 같은 옵션이 기록되지 않는다.
이 옵션들이 남아 있는 곳은 로그 첫 줄의 `Namespace(...)`뿐이다.

### 4.2 두 모델의 행동

| 모델 | 행동 | 수 |
|---|---|---:|
| 9개 (`all9_full`) | planning, current, paused, completed, repeating, dropped, dislike, neutral, **like(목표)** | 9 |
| 9개 + 파생 5개 (`all9_top5_full`) | 위 9개 + high_progress 10%, engaged_span 17일, silent_drop 180일, liked_genre 30%, deep_read 10% | 14 |
| 9개 + engaged_span (`all9span17_full`) | 위 9개 + engaged_span 17일 (PLANNING이 아니고 `created_at`에서 `updated_at`까지 17일 이상, 1,337,297행) | 10 |
| 9개 + 파생 3개 (`all9_top3_full`) | 위 9개 + high_progress 10%(3,095,158행), engaged_span 17일(1,337,297행), silent_drop 180일(851,594행) | 12 |

- 앞의 6개는 행의 `status`다. dislike와 neutral은 점수가 있지만 like가 아닌 행이고, `score_100`이 40 이하면 dislike다.
- 파생 5개는 like만 쓰는 BIPN에 하나씩 더했을 때 성능이 높았던 순서의 상위 5개다. 정의와 기준값은
  `BIPN/data/AniList/data_process.py`의 설명과 `docs/BIPN_AUX_BEHAVIOR_RESULTS.md`,
  `docs/silent_drop_and_engaged_span.md`에 있다.

### 4.3 결과

| 모델 | best epoch / 돌린 epoch | 1 epoch의 학습 행 | 학습 시간 | val Recall@20 | val NDCG@20 | test Recall@20 | test NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9개 | 10 / 20 | 8,172,059 | 약 30시간 | 0.3619 | 0.2204 | 0.3636 | 0.2220 |
| 9개 + 파생 5개 | 5 / 15 | 14,848,663 | 약 40시간 | 0.3634 | 0.2212 | 0.3655 | 0.2220 |
| 9개 + engaged_span 17일 | 11 / 21 | 9,509,356 | 약 43시간 (RTX 4060) | 0.3602 | 0.2201 | 0.3649 | 0.2220 |
| 9개 + 파생 3개 | 6 / 16 | 13,456,108 | 약 34시간 (RTX 4080) | 0.3629 | 0.2202 | 0.3669 | 0.2223 |

9개 + engaged_span 모델의 epoch별 validation NDCG@20은 epoch 6부터 평탄하다. epoch 7~16 평균은 0.2171로,
9개 모델의 같은 구간 평균(0.2183, 표준편차 0.0017)과 구분되지 않는다. like만 쓰는 BIPN에 더했을 때는
test NDCG@20이 0.1776에서 0.2100으로 올랐지만(`docs/silent_drop_and_engaged_span.md`), 9개 행동 위에서는 효과가 없다.

test @10·Hit 지표다. 9개 + engaged_span 모델과 9개 + 파생 3개 모델은 다시 채점하지 않아 @10·Hit 값이 없다.

| 모델 | Recall@10 | NDCG@10 | Hit@10 | Hit@20 |
|---|---:|---:|---:|---:|
| 9개 | 0.2643 | 0.1907 | 0.4959 | 0.6212 |
| 9개 + 파생 5개 | 0.2644 | 0.1901 | 0.4921 | 0.6195 |

### 4.4 학습 설정

세 모델의 설정은 같다. 실행 스크립트는 `BIPN/scripts/run_all_behaviors.sh`(9개),
`BIPN/scripts/run_all9_top5.sh`(9개 + 파생 5개), `BIPN/scripts/run_all9_engaged_span.bat`(9개 + engaged_span,
Windows에서 더블클릭), `BIPN/scripts/run_all9_top3.bat`(9개 + 파생 3개. 변환 데이터가 이미 있어야 하고, Python 경로가
학습한 PC의 경로로 적혀 있다)이다. 9개 + engaged_span 실행만 `--num_workers` 2를 썼다(학습 샘플을 만드는 프로세스 수이고,
모델 설정은 아니다).

| 항목 | 값 |
|---|---|
| β (`--log_reg`) / L2 (`--reg_weight`) | 0.3 / 0.001 |
| `--graph` / `--reg` | paper / lightgcn |
| 임베딩 차원 / 층 수 | 64 / 2 |
| 학습률 / decay | 0.001 / 0 |
| 배치 크기 | 1024 |
| 음성 샘플 수 (`--neg_count`) | 4 |
| 조기 종료 (`--patience`) | validation NDCG@20이 10 epoch 동안 오르지 않으면 종료 |
| seed | 2021 |

β와 L2는 사용자 10% 표본에서 9개 행동으로 고른 값이다. 9개 + 파생 5개 모델과 9개 + engaged_span 모델은 그 값을
그대로 썼고 따로 맞추지 않았다.

### 4.5 `.pth` 안의 내용과 쓰는 법

BIPN의 `.pth`는 `model.state_dict()`, 즉 가중치만 들어 있다(`BIPN/codes/trainer.py`에서 저장).

| 키 | 9개 모델 | 9개 + 파생 5개 모델 | 9개 + engaged_span 모델 | 9개 + 파생 3개 모델 |
|---|---|---|---|---|
| `bhv_embs` | 9 × 9 | 14 × 14 | 10 × 10 | 12 × 12 |
| `user_embedding.weight` | 34,776 × 64 | 34,776 × 64 | 34,776 × 64 | 34,776 × 64 |
| `item_embedding.weight` | 90,111 × 64 | 90,111 × 64 | 90,111 × 64 | 90,111 × 64 |
| `RZ.weight` | 128 × 137 | 128 × 142 | 128 × 138 | 128 × 140 |
| `U.weight` | 64 × 137 | 64 × 142 | 64 × 138 | 64 × 140 |

LightGCN과 달리 임베딩만으로는 점수를 낼 수 없다. 점수 계산에 그래프와 사용자별 like 목록이 필요하기 때문이다.
가중치를 쓰려면 다음이 맞아야 한다.

1. **변환 데이터 폴더.** 저장소에 없으므로(`.gitignore`) CSV에서 다시 만든다. `BIPN` 폴더에서 실행한다.

   ```bash
   # 9개 모델용: data/AniList_all
   python data/AniList/data_process.py --train <train.csv> --validation <validation.csv> --test <test.csv> \
       --behaviors all --out data/AniList_all

   # 9개 + 파생 5개 모델용: data/AniList_all_top5
   python data/AniList/data_process.py --train <train.csv> --validation <validation.csv> --test <test.csv> \
       --behaviors all --extra high_progress engaged_span silent_drop liked_genre deep_read \
       --cutoff 0.1 17 180 0.3 0.1 --out data/AniList_all_top5

   # 9개 + engaged_span 모델용: data/AniList_all_span
   python data/AniList/data_process.py --train <train.csv> --validation <validation.csv> --test <test.csv> \
       --behaviors all --extra engaged_span --cutoff 17 --out data/AniList_all_span

   # 9개 + 파생 3개 모델용: data/AniList_all_top3
   python data/AniList/data_process.py --train <train.csv> --validation <validation.csv> --test <test.csv> \
       --behaviors all --extra high_progress engaged_span silent_drop --cutoff 0.1 17 180 --out data/AniList_all_top3
   ```

   만든 폴더의 `data_key.txt`가 `_result.json`의 `data_key`와 같으면 같은 데이터다
   (9개: `0ec42f10d58b`, 9개 + 파생 5개: `526bea202c2a`, 9개 + engaged_span: `2ab7cf222603`,
   9개 + 파생 3개: `0d5e458cc430`).
2. **같은 모델 설정.** `BIPN/codes/model.py`의 `BIPN`을 4.4절의 값으로 만들고 `load_state_dict`로 불러온다.
   `--graph paper`를 빠뜨리면 그래프 계산이 달라져서 점수가 달라진다.
3. 사용자와 작품 번호는 1부터 시작한다(0번 행은 비어 있다). AniList id와의 대응은 변환 폴더의
   `user_ids.csv`, `title_ids.csv`에 있다.

`BIPN/codes/main.py`에는 저장된 모델을 채점만 하는 명령이 없다.

## 5. 읽을 때 주의할 점

1. **BIPN 9개와 9개 + 파생 5개의 차이는 노이즈 범위다.** validation NDCG@20 차이는 +0.0008인데, 9개 모델의
   평탄 구간(epoch 7~16)에서 epoch 사이 표준편차가 0.0017이다. test NDCG@20은 소수 5자리까지 같고
   (0.222023 대 0.222018), Hit@10과 Hit@20은 9개 + 파생 5개 쪽이 조금 낮다.
   9개 + engaged_span도 같다. validation NDCG@20 차이는 −0.0003, test NDCG@20은 소수 4자리까지 같다(0.2220).
2. **BIPN은 LightGCN 비교 기준보다 낮다.** test NDCG@20은 0.0235, test Recall@20은 0.0292~0.0311 낮다.
3. **BIPN이 LightGCN의 λ=1e-3 조합보다 높은 것은 "LightGCN보다 낫다"는 뜻이 아니다.** λ=1e-3은 정규화가
   너무 강해서 탐색에서 탈락한 조합이다. 모델끼리 비교할 때는 validation으로 고른 조합끼리 비교한다.
4. **튜닝한 정도가 다르다.** LightGCN은 전체 사용자에서 λ 3개를 탐색했고, BIPN은 사용자 10% 표본에서
   β·L2 조합 4개 중에 골랐다.
5. **단일 실행이다.** seed는 LightGCN 2020, BIPN 2021 하나씩이고, seed를 바꿔 반복한 결과는 없다.

## 6. 올리지 않은 것

| 내용 | 위치 (학습한 PC에만 있음) | 이유 |
|---|---|---|
| 변환 데이터 | `BIPN/data/AniList_all`, `BIPN/data/AniList_all_top5`, `BIPN/data/AniList_all_span`, `BIPN/data/AniList_all_top3` | 용량이 크고 CSV에서 다시 만들 수 있다(4.5절) |
| LightGCN 전처리 캐시 | `LightGCN/cache/` | 108 MB. GitHub의 파일 한도(100 MB)를 넘고, CSV에서 다시 만들어진다 |
| 이어하기 파일 | `BIPN/check_point/*_resume.pt` | 끝난 실행에서는 진행 상태만 들어 있고 가중치가 없다 |
| 10% 표본 모델 | `BIPN/check_point/all9_s10_*` | β와 L2를 고르는 데만 쓴 중간 결과다 |
| 화면 출력 로그 | `BIPN/logs/*.txt` | 진행 막대까지 들어 있어 14~20 MB다. 같은 값이 `BIPN/log/`의 로그에 있다 |
