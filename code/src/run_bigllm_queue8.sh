#!/bin/sh
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Bigger-LLM queue, version 8 (replaces run_bigllm_queue7.sh), for the report due at midnight on 12/13:
#   after the running second-seed Food.com run (q17_num_s1), a Food.com-only run as long as the rating mix (all 16,172
#   balanced Food.com examples, two passes = 32,344 examples, against the mix's 30,000), to tell whether the mix's gain
#   comes from the other datasets or from training longer; then short timing runs of Qwen3 4B and 8B (4-bit, 416
#   examples = 26 steps, enough for one speed line) to measure how long a full run would take on this laptop.
# Waits until no exp_bigllm.py is running; finished runs are skipped. Keeps the laptop awake, then restores sleep.
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
B=../results/dev_work/bigllm
LOG=$B/queue.log
export PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_PROGRESS_BARS=1
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'exp_bigllm.py' -and \$_.CommandLine -notmatch 'powershell' }).Count"; }
wait_idle() { while [ "$(busy | tr -d '\r')" != "0" ]; do sleep 30; done; }
echo "$(date +%T) queue8 waiting for running jobs" >> $LOG
wait_idle
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0 && powercfg /setactive SCHEME_CURRENT
run() {
  name=$1; shift
  wait_idle
  if [ -f $B/$name/result.json ]; then echo "$(date +%T) skip $name (done)" >> $LOG; return; fi
  echo "$(date +%T) start $name $*" >> $LOG
  $PY exp_bigllm.py $name "$@" > $B/$name.out 2>&1
  echo "$(date +%T) exit $? $name" >> $LOG
}
Q17="--model Qwen/Qwen3-1.7B --micro 8 --eval-micro 32"
run food2x_q17_num $Q17 --prompt num --train trainall --epochs 2 --eval-every 4000
run time_q4 --model Qwen/Qwen3-4B --quant 4bit --prompt num --micro 4 --eval-micro 16 --limit 416
run time_q8 --model Qwen/Qwen3-8B --quant 4bit --prompt num --micro 4 --eval-micro 16 --limit 416
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1 && powercfg /setactive SCHEME_CURRENT
echo "$(date +%T) end queue" >> $LOG
