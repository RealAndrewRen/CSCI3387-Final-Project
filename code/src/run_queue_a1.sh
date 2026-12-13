#!/bin/bash
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Task A1: stage 1 on RecipeNLG (smoke test first, then the full run). Logs in results/.
PY=~/Classes/ML_Projects/.venv/Scripts/python.exe
P=..
export OPENBLAS_NUM_THREADS=8 PYTHONWARNINGS=ignore
cd "$(dirname "$0")"
echo "start smoke $(date)"
SMOKE=1 "$PY" -u exp_m4.py smoke_s1_nlg --stage1 16 --stage1-text recipenlg > $P/results/log_m4_smoke_s1_nlg.txt 2>&1
code=$?; echo "smoke exit $code $(date)"
[ $code -ne 0 ] && { echo "end a1 (smoke failed)"; exit 1; }
"$PY" -u exp_m4.py stage1_recipenlg --stage1 30000 --stage1-text recipenlg > $P/results/log_m4_stage1_recipenlg.txt 2>&1
echo "full exit $? $(date)"
echo "end a1"
