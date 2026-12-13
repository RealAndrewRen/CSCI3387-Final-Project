# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev run of the recommender + preference sections (no M4 training): checks the new cells and times them
import time, matplotlib; matplotlib.use('Agg')
from dev_env import load_env, cells_of
ns = load_env()
ns['display'] = lambda df: print(df.to_string(max_colwidth=60) if hasattr(df, 'to_string') else df)
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
exec(m4[0], ns); exec(m4[1], ns); exec(m4[2], ns)       # imports, settings, recipe text (no model)
exec('import matplotlib.pyplot as plt', ns)
for f in ['rec_cells.py', 'rec_eval_cells.py', 'pref_cells.py']:
    for i, src in enumerate([s for k, s in cells_of(f) if k == 'code']):
        t = time.time()
        r = None
        try:
            exec(compile(src, f + str(i), 'exec'), ns)
        except Exception:
            import traceback; traceback.print_exc(); raise
        print('=== [%s cell %d] %.0fs' % (f, i, time.time() - t), flush=True)
for name in ['diag', 'cook_table', 'hist_table', 'compare']:
    if name in ns: print(name); print(ns[name].to_string())
