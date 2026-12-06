#!/usr/bin/env bash
# BIPN with the 9 AniList behaviors plus the 5 best derived behaviors ("top 5"), 14 behaviors:
#   planning, current, paused, completed, repeating, dropped, dislike, neutral,
#   high_progress 10%, engaged_span 17 days, silent_drop 180 days, liked_genre 30%, deep_read 10%,
#   like (target)
# Each derived behavior has the cut-off it kept in its own search (README, docs/).
#
#   bash scripts/run_all9_top5.sh                       # CSVs in data/AniList: train.csv, validation.csv, test.csv
#   bash scripts/run_all9_top5.sh /path/to/csv_folder   # CSVs somewhere else
#   SAMPLE=0.1 bash scripts/run_all9_top5.sh            # 10% of the users (seed 2021) instead of all users
#
# Steps (run it again after a stop and it goes on where it was):
#   1. data: data/AniList_all_top5 (SAMPLE=0.1: data/AniList_all_top5_s10). A new folder only;
#      nothing that is there already is changed.
#   2. check: it has exactly the users, titles and validation / test answers of the 9-behavior
#      data (data/AniList_all, or data/AniList_all_s10), so the scores compare with the all-9 run.
#      Skipped with a note when that folder is not there.
#   3. train with the settings the all-9 run ended on (run_all_behaviors.sh, step 5): beta
#      (--log_reg) 0.3, L2 (--reg_weight) 0.001, --graph paper --reg lightgcn --lr 0.001
#      --batch_size 1024, patience 10.
# Model name: all9_top5_full_b0.3_l2_0.001 (SAMPLE=0.1: all9_top5_s10_b0.3_l2_0.001).
# Results: check_point/<model name>_result.json, log in logs/<model name>.txt. At the end it
# prints the result next to the all-9 run's (all9_full_b0.3_l2_0.001, or all9_s10_b0.3_l2_0.001).
#
# Python: activate the env first (conda activate bipn), or set PYTHON=/path/to/python.
# GPU: DEVICE=cuda:0 by default. WORKERS=4 processes make the training samples.
set -euo pipefail

EXTRAS=(high_progress engaged_span silent_drop liked_genre deep_read)
CUTOFFS=(0.1 17 180 0.3 0.1)       # in the order of EXTRAS; days for engaged_span and silent_drop
BETA=0.3
L2=0.001
PATIENCE=10

BIPN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CSV_DIR="$(cd -- "${1:-$BIPN_DIR/data/AniList}" && pwd)"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
WORKERS="${WORKERS:-4}"
SAMPLE="${SAMPLE:-1}"
cd -- "$BIPN_DIR"
mkdir -p logs

for part in train validation test; do
    if [[ ! -f "$CSV_DIR/$part.csv" ]]; then
        echo "ERROR: $CSV_DIR/$part.csv was not found. Give the folder of the three CSVs:" >&2
        echo "       bash scripts/run_all9_top5.sh /path/to/csv_folder" >&2
        exit 1
    fi
done

if [[ "$SAMPLE" == 1 || "$SAMPLE" == 1.0 ]]; then
    SCOPE=full
    DATA=AniList_all_top5
    BASE_DATA=AniList_all
else
    SCOPE="s$(awk -v s="$SAMPLE" 'BEGIN { printf "%g", s * 100 }')"     # 0.1 -> s10
    DATA="AniList_all_top5_$SCOPE"
    BASE_DATA="AniList_all_$SCOPE"
fi
NAME="all9_top5_${SCOPE}_b${BETA}_l2_$L2"
BASE_NAME="all9_${SCOPE}_b${BETA}_l2_$L2"

# 1. data
echo "== data: data/$DATA (9 behaviors + ${EXTRAS[*]})"
"$PY" data/AniList/data_process.py --train "$CSV_DIR/train.csv" --validation "$CSV_DIR/validation.csv" \
    --test "$CSV_DIR/test.csv" --behaviors all --extra "${EXTRAS[@]}" --cutoff "${CUTOFFS[@]}" \
    --sample "$SAMPLE" --seed 2021 --out "data/$DATA"

# 2. same users, titles and answers as the 9-behavior data
if [[ -f "data/$BASE_DATA/split_report.txt" ]]; then
    for f in user_ids.csv title_ids.csv validation.txt test.txt; do
        if ! cmp -s "data/$DATA/$f" "data/$BASE_DATA/$f"; then
            echo "ERROR: data/$DATA/$f differs from data/$BASE_DATA/$f" >&2
            echo "       (other CSVs or another seed?) The scores would not compare; stopping." >&2
            exit 1
        fi
    done
    echo "== check: $DATA has the same users, titles and answers as $BASE_DATA"
else
    echo "== check skipped: data/$BASE_DATA is not here, so it was not compared with the 9-behavior data"
fi

# 3. train
if [[ -f "check_point/${NAME}_result.json" ]]; then
    echo "== $NAME: done already"
else
    echo "== $NAME: training (log: logs/$NAME.txt)"
    "$PY" codes/main.py --data_name "anilist_${DATA#AniList_}" --data_dir "./data/$DATA" --device "$DEVICE" \
        --graph paper --reg lightgcn --reg_weight "$L2" --log_reg "$BETA" --lr 0.001 --decay 0 \
        --batch_size 1024 --epochs 500 --patience "$PATIENCE" --num_workers "$WORKERS" \
        --model_name "$NAME" --resume --save_minutes 30 2>&1 | tee -a "logs/$NAME.txt"
    if [[ ! -f "check_point/${NAME}_result.json" ]]; then   # main.py logs an error and still exits 0
        echo "ERROR: $NAME did not finish, see logs/$NAME.txt. Run this script again to go on from the last save." >&2
        exit 1
    fi
fi

# result, next to the all-9 run's (the best epoch is chosen by validation ndcg@20; test is only reported)
"$PY" - "$BASE_NAME" "$NAME" <<'EOF'
import json, os, sys
for name in sys.argv[1:]:
    path = 'check_point/%s_result.json' % name
    if not os.path.exists(path):
        print('   %-30s no result here (%s)' % (name, path))
        continue
    with open(path) as f:
        r = json.load(f)
    print('   %-30s best epoch %2d | validation recall@20 %.4f ndcg@20 %.4f | test recall@20 %.4f ndcg@20 %.4f'
          % (name, r['best_epoch'], r['validation']['recall@20'], r['validation']['ndcg@20'],
             r['test']['recall@20'], r['test']['ndcg@20']))
EOF
