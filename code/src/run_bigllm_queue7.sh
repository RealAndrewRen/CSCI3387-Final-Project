#!/bin/sh
# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Bigger-LLM queue, version 7 (replaces run_bigllm_queue6.sh): report due tonight, so only the running
# second-seed Food.com run (q17_num_s1) is finished; the rating-mix repeat, 4B and 8B runs are dropped.
# Waits until no exp_bigllm.py is running, then restores the lid-close sleep setting.
cd "$(dirname "$0")"
B=../results/dev_work/bigllm
LOG=$B/queue.log
busy() { powershell -NoProfile -Command "@(Get-CimInstance Win32_Process | ? { \$_.CommandLine -match 'exp_bigllm.py' -and \$_.CommandLine -notmatch 'powershell' }).Count"; }
wait_idle() { while [ "$(busy | tr -d '\r')" != "0" ]; do sleep 60; done; }
echo "$(date +%T) queue7 waiting for q17_num_s1 (rest dropped for the deadline)" >> $LOG
wait_idle
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 1 && powercfg /setactive SCHEME_CURRENT
echo "$(date +%T) end queue" >> $LOG
