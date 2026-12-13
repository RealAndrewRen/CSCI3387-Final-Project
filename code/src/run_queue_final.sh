#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# After the Milestone 2 feedback runs: test the new notebook cells, rebuild the notebook with them, and refresh the
# report. Waits until run_queue_more.sh has finished (its "end feedback" line in results/gpu_queue.txt).
#   1. src/dev_new_cells.py runs every new cell on its own (tiny M4 on the GPU; learning curve; evaluator);
#   2. only if that passes: build_notebook.py (about 2 hours; the executed notebook in place is replaced only when the
#      run succeeds);
#   3. report/extract_results.py and report/extract_dev.py, then latexmk on both report versions.
# Start from project_milestone3 with:  bash src/run_queue_final.sh
P=~/Classes/ML_Projects/project_milestone3
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONWARNINGS=ignore
[ -n "$NO_WAIT" ] || until tail -1 $P/results/gpu_queue.txt | grep -q "^end feedback"; do sleep 60; done   # NO_WAIT=1: start now
note() { echo "$1 $(date +%H:%M)" >> $P/results/gpu_queue.txt; }
note "--- final queue"
cd $P/src
note "start new_cells"
"$PY" -u dev_new_cells.py > $P/results/log_new_cells.txt 2>&1; code=$?; echo "exit $code" >> $P/results/log_new_cells.txt
note "end new_cells"
if [ $code -ne 0 ]; then note "end final (new cells failed: no rebuild)"; exit 1; fi
cd $P
note "start rebuild"
"$PY" -u build_notebook.py > $P/results/build_log.txt 2>&1; code=$?; echo "exit $code" >> $P/results/build_log.txt
note "end rebuild2"
if [ $code -ne 0 ]; then note "end final (rebuild failed)"; exit 1; fi
cd $P/report
note "start report"
{ "$PY" -u extract_results.py && "$PY" -u extract_dev.py && latexmk -pdf -interaction=nonstopmode -halt-on-error andrew_preview.tex \
  && latexmk -pdf -interaction=nonstopmode -halt-on-error andrew_preview_full.tex; } > $P/results/log_report.txt 2>&1
echo "exit $?" >> $P/results/log_report.txt
note "end report"
note "end final"
