#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Rebuild of 2026-12-03: content risk in the XGBoost section (the recommender uses it) and the dish-matching fix in
# recipe_app.py (a recipe counts as every dish phrase in its name). Both were tested beforehand with
# dev_risk_dish_cells.py. Keeps the laptop awake during the run; the report is refreshed by hand afterwards.
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
note() { echo "$1 $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
rm -f $P/results/dev_work/stop_keep_awake
"$PY" $P/src/keep_awake.py $P/results/dev_work/stop_keep_awake 8 > /dev/null 2>&1 &
cd $P
cp GroupB_Milestone3.ipynb results/dev_work/GroupB_Milestone3_before_dec3.ipynb
rm -rf results/dev_work/recipe_app_bundle_before_dec3 && cp -r recipe_app_bundle results/dev_work/recipe_app_bundle_before_dec3
cp results/build_log.txt results/build_log_before_dec3.txt 2>/dev/null
note "start rebuild dec3"
"$PY" -u build_notebook.py > results/build_log.txt 2>&1; code=$?; echo "exit $code" >> results/build_log.txt
note "end rebuild dec3 (exit $code)"
touch results/dev_work/stop_keep_awake
