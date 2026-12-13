#!/bin/sh
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Bigger-LLM queue, version 6 (replaces run_bigllm_queue5.sh): the second-seed repeats are back (the helper could not run them).
#   Food.com: Qwen3 1.7B with and without the numbers; each other rating dataset on its own (Amazon grocery, Yelp,
#   Allrecipes); Food.com plus 6,000 examples from each other rating dataset; Food.com plus those plus 6,000 each
#   from the choice data (Instacart, MyFitnessPal); a second seed of the Food.com and rating-mix runs; then 4B and 8B.
# Waits until no exp_bigllm.py is running; finished runs are skipped and stopped ones resume.
# Keeps the laptop awake with the lid closed on AC, then restores sleep.
cd "$(dirname "$0")"
PY=../../.venv/Scripts/python.exe
B=../results/dev_work/bigllm
LOG=$B/queue.log
export PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 HF_HUB_DISABLE_PROGRESS_BARS=1
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'exp_bigllm.py' -and \$_.CommandLine -notmatch 'powershell' }).Count"; }
wait_idle() { while [ "$(busy | tr -d '\r')" != "0" ]; do sleep 60; done; }
echo "$(date +%T) queue6 waiting for running jobs" >> $LOG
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
need() { i=0; while [ ! -f $B/$1 ] && [ $i -lt 180 ]; do sleep 60; i=$((i+1)); done; }
Q17="--model Qwen/Qwen3-1.7B --micro 8 --eval-micro 32"
RATE=ext_yelp.parquet:train12k:6000,ext_amazon.parquet:train12k:6000,ext_allrecipes.parquet:train12k:6000
run q17_num   $Q17 --prompt num
run q17_plain $Q17 --prompt plain
run amz_q17_num  $Q17 --prompt num --data ext_amazon.parquet
run yelp_q17_num $Q17 --prompt num --data ext_yelp.parquet
run allr_q17_num $Q17 --prompt num --data ext_allrecipes.parquet
run mixr_q17_num $Q17 --prompt num --eval-every 4000 --extra-train $RATE
need ext_instacart.parquet
need ext_mfp.parquet
run mixa_q17_num $Q17 --prompt num --eval-every 4000 --extra-train $RATE,ext_instacart.parquet:train12k:6000,ext_mfp.parquet:train12k:6000
# second seed of the two runs that differ (Food.com alone vs + other rating data)
run q17_num_s1  $Q17 --prompt num --seed 1
run mixr_q17_num_s1 $Q17 --prompt num --eval-every 4000 --extra-train $RATE --seed 1
run q4_num    --model Qwen/Qwen3-4B --quant 4bit --prompt num --micro 4 --eval-micro 16
run q8_num    --model Qwen/Qwen3-8B --quant 4bit --prompt num --micro 4 --eval-micro 16
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1 && powercfg /setactive SCHEME_CURRENT
echo "$(date +%T) end queue" >> $LOG
