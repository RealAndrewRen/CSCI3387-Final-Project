#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Remaining experiments, one GPU job at a time, then the notebook rebuild. Paused on 2026-11-23 (laptop low on
# resources); restart with:   bash src/run_queue.sh   (from project_milestone3; takes about 5-6 hours).
# Each job logs to results/log_<name>.txt and ends with "exit <code>"; results/gpu_queue.txt lists start/end times.
# Delete lines of jobs that are already done before restarting.
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
cd $P/src
run() { name=$1; shift; echo "start $name $(date +%H:%M)" >> $P/results/gpu_queue.txt
        "$PY" -u "$@" > $P/results/log_$name.txt 2>&1; echo "exit $?" >> $P/results/log_$name.txt
        echo "end $name $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
run prompt    exp_prompt.py                                   # A4: numbers in the prompt (~25 min)
run seq       exp_seq.py                                      # choice model + sequence model (fixed), SVD, topics (~20 min)
run m4_desc   exp_m4.py desc --desc                           # candidate description in the prompt (~30 min)
run m4_a1     exp_m4.py a1 --all-examples --epochs 2 --eval-every 4000 --stack   # A1 + A5 stacking (~75 min)
run m4_lora   exp_m4.py lora --lora                           # A2: LoRA on all blocks (~40 min)
run m4_stage1 exp_m4.py stage1 --stage1 12000                 # A3: recipe-text pretraining first (~30 min)
run m4_choice exp_m4_choice.py                                # A6: M4 on the choice target (~45 min)
cd $P
echo "start rebuild $(date +%H:%M)" >> $P/results/gpu_queue.txt
"$PY" -u build_notebook.py > $P/results/build_log.txt 2>&1; echo "exit $?" >> $P/results/build_log.txt
echo "end rebuild $(date +%H:%M)" >> $P/results/gpu_queue.txt
