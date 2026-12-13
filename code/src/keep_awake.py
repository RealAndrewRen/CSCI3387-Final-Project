# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Keep Windows awake (system and screen) until the stop file exists or max_hours pass; nothing in the power
settings changes, and Windows releases the request when this process exits.
usage: python keep_awake.py STOP_FILE [max_hours]"""
import ctypes, os, sys, time
stop, max_h = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 16
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
t = time.time()
print('keeping awake until %s exists (at most %.0f h)' % (stop, max_h), flush=True)
while not os.path.exists(stop) and time.time() - t < max_h * 3600:
    time.sleep(30)
print('released after %.1f h' % ((time.time() - t) / 3600), flush=True)
