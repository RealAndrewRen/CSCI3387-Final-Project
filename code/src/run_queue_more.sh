#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Milestone 2 feedback experiments (2026-11-23). Waits until run_queue_rest.sh has finished (its "end rebuild" line in
# results/gpu_queue.txt), so the laptop never runs two big jobs at once (memory), then:
#   0. A1 + A5 again (the first run spilled out of GPU memory during stacking and was stopped);
#   1. quick tests of the two new stage-1 texts (recipe-review pairs; one user's consecutive recipes);
#   2. if both pass, the full runs (same settings as the stage1 job: 12,000 texts, then the usual fine-tuning);
#   3. the learning curves and the star-rating regression (CPU);
#   4. the "Task X" evaluator: requests from the app's test users, our recommender on them, the evaluation.
# Start from project_milestone3 with:  bash src/run_queue_more.sh
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
until tail -1 $P/results/gpu_queue.txt | grep -q "^end rebuild"; do sleep 60; done
echo "--- feedback queue $(date +%H:%M)" >> $P/results/gpu_queue.txt
cd $P/src
run() { name=$1; shift; echo "start $name $(date +%H:%M)" >> $P/results/gpu_queue.txt
        "$PY" -u "$@" > $P/results/log_$name.txt 2>&1; echo "exit $?" >> $P/results/log_$name.txt
        echo "end $name $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
run m4_a1 exp_m4.py a1 --all-examples --epochs 2 --eval-every 4000 --stack   # A1 + A5 again, with the 90% GPU cap (~75 min)
export SMOKE=1
run smoke_s1_review exp_m4.py smoke_s1_review --stage1 16 --stage1-text review
run smoke_s1_user   exp_m4.py smoke_s1_user --stage1 16 --stage1-text user
unset SMOKE
if tail -1 $P/results/log_smoke_s1_review.txt | grep -q "^exit 0" && tail -1 $P/results/log_smoke_s1_user.txt | grep -q "^exit 0"; then
  run m4_stage1_review exp_m4.py stage1_review --stage1 12000 --stage1-text review   # recipe + review pairs (~35 min)
  run m4_stage1_user   exp_m4.py stage1_user --stage1 12000 --stage1-text user       # one user's recipes in a row (~35 min)
fi
run learning_curve exp_learning_curve.py                                                   # CPU (~45 min)
run llm_requests exp_llm_baseline.py requests --n 100        # "Task X" requests from the app's test users (~5 min)
run llm_ours     exp_llm_baseline.py ours                    # our recommender on them (~1 min)
run llm_eval     exp_llm_baseline.py evaluate                # the evaluator (Claude's answers come later, by hand)
echo "end feedback $(date +%H:%M)" >> $P/results/gpu_queue.txt
