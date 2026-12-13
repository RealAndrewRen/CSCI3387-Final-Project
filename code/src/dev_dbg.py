# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import sys
from dev_env import load_env, cells_of
ns = load_env()
ns['display'] = lambda df: print(df.to_string(max_colwidth=70))
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for src in m4[:3]: exec(src, ns)
for src in [s for k, s in cells_of('rec_cells.py') if k == 'code']: exec(src, ns)
ns['cells_of'] = cells_of
exec(open(sys.argv[1]).read(), ns)
