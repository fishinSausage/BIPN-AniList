@echo off
rem Top 3 run (all users): the 9 behaviors + high_progress 10% + engaged_span 17 days + silent_drop 180 days,
rem with the all9 setting of run_all_behaviors.sh. Running this again continues from the last save.
cd /d "%~dp0.."
set NAME=all9_top3_full_b0.3_l2_0.001
if exist check_point\%NAME%_result.json (
    echo Already finished: check_point\%NAME%_result.json
    pause
    exit /b 0
)
echo Training %NAME% - progress is written to BIPN\logs\%NAME%.txt
echo Closing this window stops the training. Run this file again to continue.
"C:\Users\kun85\AppData\Local\Programs\Python\Python310\python.exe" -u codes\main.py --data_name anilist_all_top3 --data_dir ./data/AniList_all_top3 --device cuda:0 --graph paper --reg lightgcn --reg_weight 0.001 --log_reg 0.3 --lr 0.001 --decay 0 --batch_size 1024 --epochs 500 --patience 10 --num_workers 4 --model_name %NAME% --resume --save_minutes 30 >> logs\%NAME%.txt 2>&1
if exist check_point\%NAME%_result.json (echo Finished: check_point\%NAME%_result.json) else (echo Stopped before the end. Run this file again to continue.)
pause
