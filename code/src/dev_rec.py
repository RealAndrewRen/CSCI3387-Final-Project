# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import sys, time
from dev_env import load_env, cells_of
ns = load_env()
ns['display'] = lambda df: print(df.to_string(max_colwidth=70))
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for src in m4[:3]:
    exec(src, ns)
for f in ['rec_cells.py', 'rec_eval_cells.py'][:int(sys.argv[1])]:
    for i, src in enumerate([s for k, s in cells_of(f) if k == 'code']):
        if len(sys.argv) > 2 and f == 'rec_eval_cells.py' and i >= int(sys.argv[2]):
            break
        t = time.time(); exec(src, ns); print(f'--- [{f} {i}] {time.time()-t:.1f}s', flush=True)
