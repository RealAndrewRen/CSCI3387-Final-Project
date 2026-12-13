#!/bin/sh
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Bigger-LLM queue, reordered (replaces run_bigllm_queue.sh): Food.com size ladder, the other datasets, Food.com with
# the other datasets' examples added, and the 8B model last. Waits for any running exp_bigllm.py first; finished runs
# are skipped and stopped ones resume. Keeps the laptop awake with the lid closed on AC, then restores sleep.
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
B=../results/dev_work/bigllm
LOG=$B/queue.log
export PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_PROGRESS_BARS=1
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'exp_bigllm.py' -and \$_.CommandLine -notmatch 'powershell' }).Count"; }
echo "$(date +%T) queue2 waiting for running jobs" >> $LOG
while [ "$(busy | tr -d '\r')" != "0" ]; do sleep 60; done
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0 && powercfg /setactive SCHEME_CURRENT
run() {
  name=$1; shift
  if [ -f $B/$name/result.json ]; then echo "$(date +%T) skip $name (done)" >> $LOG; return; fi
  echo "$(date +%T) start $name $*" >> $LOG
  $PY exp_bigllm.py $name "$@" > $B/$name.out 2>&1
  echo "$(date +%T) exit $? $name" >> $LOG
}
need() {   # wait up to 3 hours for a prompt file from ext_build.py
  i=0; while [ ! -f $B/$1 ] && [ $i -lt 180 ]; do sleep 60; i=$((i+1)); done
}
Q17="--model Qwen/Qwen3-1.7B --micro 8 --eval-micro 32"
run q17_num   $Q17 --prompt num
run q17_plain $Q17 --prompt plain
run q4_num    --model Qwen/Qwen3-4B --quant 4bit --prompt num --micro 4 --eval-micro 16
run amz_q17_num $Q17 --prompt num --data ext_amazon.parquet
need ext_yelp.parquet
run yelp_q17_num $Q17 --prompt num --data ext_yelp.parquet
run mix_q17_num $Q17 --prompt num --eval-every 4000 --extra-train ext_yelp.parquet:train12k,ext_amazon.parquet:train12k
run q8_num    --model Qwen/Qwen3-8B --quant 4bit --prompt num --micro 4 --eval-micro 16
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1 && powercfg /setactive SCHEME_CURRENT
echo "$(date +%T) end queue" >> $LOG
