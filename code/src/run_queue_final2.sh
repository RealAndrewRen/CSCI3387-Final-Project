#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Second rebuild (2026-11-30 evening): the improved XGBoost in its own section and in the recommender, and the word-list
# fixes. Waits until the first rebuild queue has finished (a new "end final" line), then rebuilds and refreshes
# the report. The changed cells were tested beforehand (xgb, rec, rec_eval and data cells on the Milestone 2 data).
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
N0=$(grep -c '^end final' $P/results/gpu_queue.txt)
until [ "$(grep -c '^end final' $P/results/gpu_queue.txt)" -gt "$N0" ]; do sleep 60; done
note() { echo "$1 $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
note "--- second rebuild queue"
cd $P
cp results/build_log.txt results/build_log_first.txt 2>/dev/null
note "start rebuild"
"$PY" -u build_notebook.py > $P/results/build_log.txt 2>&1; code=$?; echo "exit $code" >> $P/results/build_log.txt
note "end rebuild2"
if [ $code -ne 0 ]; then note "end second (rebuild failed)"; exit 1; fi
cd $P/report
note "start report"
{ "$PY" -u extract_results.py && "$PY" -u extract_dev.py && latexmk -pdf -interaction=nonstopmode -halt-on-error andrew_preview.tex \
  && latexmk -pdf -interaction=nonstopmode -halt-on-error andrew_preview_full.tex; } > $P/results/log_report.txt 2>&1
echo "exit $?" >> $P/results/log_report.txt
note "end report"
note "end second"
