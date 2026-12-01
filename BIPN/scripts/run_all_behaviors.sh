#!/usr/bin/env bash
# BIPN as written in the BCIPM paper (arXiv 2404.18166), with all 9 AniList behaviors:
#   planning, current, paused, completed, repeating, dropped, dislike, neutral, like (target)
# Like Yelp / ML10M in the paper, dislike and neutral are auxiliary behaviors too.
#
#   bash scripts/run_all_behaviors.sh /path/to/csv_folder     # folder with train.csv, validation.csv, test.csv
#
# Steps (one GPU job at a time; run it again after a stop and it goes on where it was):
#   1. data: AniList_all_s10 (10% of users, seed 2021) and AniList_all (all users), 9 behaviors.
#      New folders only; nothing that is there already is changed.
#   2. check: the 10% sample has exactly the users, titles and validation / test answers of
#      AniList_likes_s10, so its scores compare with the likes-only runs on that sample.
#   3. 10% sample, beta (--log_reg) 0.3, 0.1, 0.5 with L2 (--reg_weight) 0.01. The rest is the best
#      likes-only setting on the sample: --graph paper --reg lightgcn --lr 0.001 --batch_size 1024.
#      Patience 10 (likes only used 30): an epoch goes over the rows of all 9 behaviors, 13 times
#      the likes, so 10 epochs here are still more training steps than 30 were.
#   4. the best of these beta with L2 0.001: 9 times the training rows may want less L2.
#   5. the run with the best VALIDATION ndcg@20 of steps 3-4 (test is only reported) is trained
#      on all users, patience 10.
# Results: check_point/<model name>_result.json, logs in logs/.
#
# Python: activate the env first (conda activate bipn), or set PYTHON=/path/to/python.
# GPU: DEVICE=cuda:0 by default. WORKERS=4 processes make the training samples.
set -euo pipefail

CSV_DIR="${1:?usage: bash scripts/run_all_behaviors.sh /path/to/csv_folder}"
CSV_DIR="$(cd -- "$CSV_DIR" && pwd)"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-cuda:0}"
WORKERS="${WORKERS:-4}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."      # the BIPN folder
mkdir -p logs

convert() {  # out_folder, then data_process.py options
    local out="$1"; shift
    "$PY" data/AniList/data_process.py --train "$CSV_DIR/train.csv" --validation "$CSV_DIR/validation.csv" \
        --test "$CSV_DIR/test.csv" --out "data/$out" "$@"
}

train() {  # data_folder, model_name, beta, l2, patience
    local data="$1" name="$2" beta="$3" l2="$4" patience="$5"
    if [[ -f "check_point/${name}_result.json" ]]; then
        echo "== $name: done already"; return
    fi
    echo "== $name: training (log: logs/$name.txt)"
    "$PY" codes/main.py --data_name "anilist_${data#AniList_}" --data_dir "./data/$data" --device "$DEVICE" \
        --graph paper --reg lightgcn --reg_weight "$l2" --log_reg "$beta" --lr 0.001 --decay 0 \
        --batch_size 1024 --epochs 500 --patience "$patience" --num_workers "$WORKERS" \
        --model_name "$name" --resume --save_minutes 30 2>&1 | tee -a "logs/$name.txt"
    if [[ ! -f "check_point/${name}_result.json" ]]; then   # main.py logs an error and still exits 0
        echo "ERROR: $name did not finish, see logs/$name.txt. Run this script again to go on from the last save." >&2
        exit 1
    fi
}

best() {  # model names -> "beta l2" of the one with the best validation ndcg@20 (test is only printed)
    "$PY" - "$@" <<'EOF'
import json, sys
res = {n: json.load(open('check_point/%s_result.json' % n)) for n in sys.argv[1:]}
for n, r in res.items():
    print('   %-28s validation ndcg@20 %.4f  test ndcg@20 %.4f' % (n, r['validation']['ndcg@20'], r['test']['ndcg@20']),
          file=sys.stderr)
b = max(res, key=lambda n: res[n]['validation']['ndcg@20'])
print(res[b]['settings']['log_reg'], res[b]['settings']['reg_weight'])
EOF
}

# 1. data
[[ -f data/AniList_likes_s10/split_report.txt ]] || convert AniList_likes_s10 --behaviors like --sample 0.1 --seed 2021
convert AniList_all_s10 --behaviors all --sample 0.1 --seed 2021
convert AniList_all --behaviors all

# 2. same users, titles and answers as the likes-only sample
for f in user_ids.csv title_ids.csv validation.txt test.txt; do
    if ! cmp -s "data/AniList_all_s10/$f" "data/AniList_likes_s10/$f"; then
        echo "ERROR: data/AniList_all_s10/$f differs from data/AniList_likes_s10/$f" >&2
        echo "       (other CSVs or another seed?) The scores would not compare; stopping." >&2
        exit 1
    fi
done
echo "== check: AniList_all_s10 has the same users, titles and answers as AniList_likes_s10"

# 3. beta on the 10% sample, L2 0.01
RUNS=()
for beta in 0.3 0.1 0.5; do
    train AniList_all_s10 "all9_s10_b$beta" "$beta" 0.01 10
    RUNS+=("all9_s10_b$beta")
done
PICK="$(best "${RUNS[@]}")"     # a separate line, so set -e stops the script if best fails
read -r BETA _ <<< "$PICK"
echo "== best beta with L2 0.01 (validation): $BETA"

# 4. that beta with L2 0.001
train AniList_all_s10 "all9_s10_b${BETA}_l2_0.001" "$BETA" 0.001 10
RUNS+=("all9_s10_b${BETA}_l2_0.001")
PICK="$(best "${RUNS[@]}")"
read -r BETA L2 <<< "$PICK"
echo "== best on the sample (validation): beta $BETA, L2 $L2"

# 5. all users
train AniList_all "all9_full_b${BETA}_l2_$L2" "$BETA" "$L2" 10
best "all9_full_b${BETA}_l2_$L2" > /dev/null
