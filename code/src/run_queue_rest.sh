#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# REMAINING experiments + notebook rebuild (paused 2026-11-23). Restart from project_milestone3 with:  bash src/run_queue_rest.sh
# Before a long run, smoke-test the M4 scripts (about 3 min each; passed 2026-11-23):
#   SMOKE=1 python exp_m4.py smoke --desc --lora --stage1 16 --epochs 2 --stack      and      SMOKE=1 python exp_m4_choice.py
# (on Windows an empty CUDA_VISIBLE_DEVICES does not hide the GPU; use CUDA_VISIBLE_DEVICES=-1 to force the CPU)
# Each job logs to results/log_<name>.txt and ends with "exit <code>"; results/gpu_queue.txt lists start/end times.
# Delete lines of jobs that are already done before restarting.
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
cd $P/src
run() { name=$1; shift; echo "start $name $(date +%H:%M)" >> $P/results/gpu_queue.txt
        "$PY" -u "$@" > $P/results/log_$name.txt 2>&1; echo "exit $?" >> $P/results/log_$name.txt
        echo "end $name $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
# run prompt    exp_prompt.py   (done 12:28)
# run seq       exp_seq.py      (done 12:36)
run m4_desc   exp_m4.py desc --desc                           # candidate description in the prompt (~30 min)
run m4_a1     exp_m4.py a1 --all-examples --epochs 2 --eval-every 4000 --stack   # A1 + A5 stacking (~75 min)
run m4_lora   exp_m4.py lora --lora                           # A2: LoRA on all blocks (~40 min)
run m4_stage1 exp_m4.py stage1 --stage1 12000                 # A3: recipe-text pretraining first (~30 min)
run m4_choice exp_m4_choice.py                                # A6: M4 on the choice target (~45 min)
cd $P
echo "start rebuild $(date +%H:%M)" >> $P/results/gpu_queue.txt
"$PY" -u build_notebook.py > $P/results/build_log.txt 2>&1; echo "exit $?" >> $P/results/build_log.txt
echo "end rebuild $(date +%H:%M)" >> $P/results/gpu_queue.txt
