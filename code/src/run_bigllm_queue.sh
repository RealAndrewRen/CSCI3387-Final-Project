#!/bin/sh
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Bigger-LLM runs (exp_bigllm.py), one after another. Each run resumes if restarted.
# Keeps the laptop awake with the lid closed on AC while it runs, then restores the lid action (sleep).
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
LOG=../results/dev_work/bigllm/queue.log
export PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_PROGRESS_BARS=1
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0 && powercfg /setactive SCHEME_CURRENT
run() {
  name=$1; shift
  if [ -f ../results/dev_work/bigllm/$name/result.json ]; then echo "$(date +%T) skip $name (done)" >> $LOG; return; fi
  echo "$(date +%T) start $name $*" >> $LOG
  $PY exp_bigllm.py $name "$@" > ../results/dev_work/bigllm/$name.out 2>&1
  echo "$(date +%T) exit $? $name" >> $LOG
}
run q17_num   --model Qwen/Qwen3-1.7B --prompt num   --micro 8 --eval-micro 32
run q17_plain --model Qwen/Qwen3-1.7B --prompt plain --micro 8 --eval-micro 32
run q4_num    --model Qwen/Qwen3-4B --quant 4bit --prompt num --micro 4 --eval-micro 16
run q8_num    --model Qwen/Qwen3-8B --quant 4bit --prompt num --micro 4 --eval-micro 16
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1 && powercfg /setactive SCHEME_CURRENT
echo "$(date +%T) end queue" >> $LOG
