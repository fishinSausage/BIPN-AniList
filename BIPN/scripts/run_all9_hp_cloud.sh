#!/usr/bin/env bash
# BIPN with all 9 AniList behaviors + high_progress (cut-off 10%), all users, on a rented GPU.
# Behaviors: planning, current, paused, completed, repeating, dropped, dislike, neutral,
# high_progress, like (target). Settings are the all9 baseline (BIPN_ALL9_BASELINE.md):
# beta (--log_reg) 0.3, L2 (--reg_weight) 0.001, --graph paper --reg lightgcn, lr 0.001,
# batch 1024, patience 10. Compare with all9 alone on all users: val NDCG@20 0.2204, test 0.2220.
#
# Run from the bundle folder (the one with codes/ and data/):
#   bash run_all9_hp_cloud.sh start    install what is missing, check the GPU, train in the background
#   bash run_all9_hp_cloud.sh status   progress: finished epochs, the current batch, the result when done
#   bash run_all9_hp_cloud.sh stop     stop training (start again goes on from the last save)
# Closing the SSH window does not stop the training. It saves every 30 minutes; after a stop or a
# restart of the machine, "start" goes on from the last save.
# Results: check_point/all9hp_full_b0.3_l2_0.001_result.json; output in logs/all9hp_full.txt.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PY="${PYTHON:-python}"
DATA="${DATA:-AniList_all_hp}"            # the converted data folder in data/
RUN_NAME="${RUN_NAME:-all9hp_full_b0.3_l2_0.001}"  # model name: check_point/<RUN_NAME>_result.json
EPOCHS="${EPOCHS:-500}"                    # upper limit; patience 10 ends it (about 20 epochs)
WORKERS="${WORKERS:-4}"
DEVICE="${DEVICE:-cuda:0}"
LOG="logs/all9hp_full.txt"
[[ "$RUN_NAME" == all9hp_full_b0.3_l2_0.001 ]] || LOG="logs/$RUN_NAME.txt"
RESULT="check_point/${RUN_NAME}_result.json"

running() { pgrep -f -- "--model_name $RUN_NAME( |\$)" > /dev/null 2>&1; }

show_result() {
    "$PY" - "$RESULT" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
v, t = r['validation'], r['test']
print('RESULT  best epoch %d   val NDCG@20 %.4f  R@20 %.4f   test NDCG@20 %.4f  R@20 %.4f'
      % (r['best_epoch'], v['ndcg@20'], v['recall@20'], t['ndcg@20'], t['recall@20']))
print('        all9 alone:     val NDCG@20 0.2204  R@20 0.3619   test NDCG@20 0.2220  R@20 0.3636')
EOF
}

case "${1:-}" in
start)
    if [[ -f "$RESULT" ]]; then echo "Finished already."; show_result; exit 0; fi
    if running; then echo "Already training. See: bash $0 status"; exit 0; fi
    [[ -f "data/$DATA/data_key.txt" && -f "data/$DATA/behaviors.json" ]] || {
        echo "ERROR: data/$DATA is missing or incomplete. Unzip the bundle here first." >&2; exit 1; }
    echo "== packages"
    "$PY" -c "import torch, numpy" || { echo "ERROR: PyTorch is missing. Use the PyTorch (Vast) template." >&2; exit 1; }
    "$PY" -c "import loguru, sklearn, scipy, tqdm" 2>/dev/null || "$PY" -m pip install -q loguru scikit-learn scipy tqdm
    echo "== GPU"
    "$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to PyTorch'; print(torch.__version__, torch.cuda.get_device_name(0)); torch.zeros(1).cuda()"
    mkdir -p logs check_point
    RESUME=""
    ls check_point/"$RUN_NAME"* > /dev/null 2>&1 && RESUME=" (going on from the last save)"
    echo "== training $RUN_NAME on data/$DATA$RESUME"
    nohup setsid "$PY" codes/main.py --data_name anilist_all_hp --data_dir "./data/$DATA" --device "$DEVICE" \
        --graph paper --reg lightgcn --reg_weight 0.001 --log_reg 0.3 --lr 0.001 --decay 0 \
        --batch_size 1024 --epochs "$EPOCHS" --patience 10 --num_workers "$WORKERS" \
        --model_name "$RUN_NAME" --resume --save_minutes 30 >> "$LOG" 2>&1 < /dev/null &
    sleep 5
    if running; then
        echo "Started. You can close this window. Check with: bash $0 status"
    else
        echo "ERROR: it stopped right away. Last lines of $LOG:" >&2; tail -n 20 "$LOG" >&2; exit 1
    fi
    ;;
status)
    if [[ -f "$RESULT" ]]; then echo "Finished."; show_result; exit 0; fi
    if running; then echo "Training is running."; else echo "Training is NOT running (start it with: bash $0 start)."; fi
    [[ -f "$LOG" ]] || exit 0
    tr '\r' '\n' < "$LOG" | grep -a -E "epoch [0-9]+ .*Train loss|validate [0-9]+ cost" | tail -n 6 || true
    tr '\r' '\n' < "$LOG" | sed -e 's/\x1b\[[0-9;]*m//g' | grep -a -E "Train +[0-9]+: .*it" | tail -n 1 || true
    tr '\r' '\n' < "$LOG" | grep -a -E "Error|Traceback|out of memory" | tail -n 3 || true
    ;;
stop)
    if running; then pkill -f -- "--model_name $RUN_NAME( |\$)"; echo "Stopped. Start again with: bash $0 start"
    else echo "Not running."; fi
    ;;
*)
    echo "usage: bash $0 start | status | stop"; exit 1
    ;;
esac
