# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# SUPERSEDED by dev_bundle.py (the app now lives in recipe_app.py); kept for reference, no longer runs as is.
# Dev test of the new-person recommendation section (skips M4 training and the slow checks)
import time, matplotlib; matplotlib.use('Agg')
from dev_env import load_env, cells_of
ns = load_env()
ns['display'] = lambda x: print(x.data[:3000] if hasattr(x, 'data') else (x.to_string() if hasattr(x, 'to_string') else x))
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for i in (0, 1, 2): exec(m4[i], ns)
for src in [s for k, s in cells_of('rec_cells.py') if k == 'code']: exec(src, ns)
pref = [s for k, s in cells_of('pref_cells.py') if k == 'code']
for i in (1, 2): exec(pref[i], ns)                 # pipeline code (adapters + experiment functions)
exec("pref_fc, review_vec = foodcom(globals(), with_reviews=False)\npref_res = {}\n"
     "pref_res['Food.com, no reviews'], S_fc = run_experiment(pref_fc, 10, 11, 10, 60, use_reviews=False, label='nr', verbose=False)", ns)
for i, src in enumerate([s for k, s in cells_of('more_cells.py') if k == 'code']):
    t = time.time(); exec(compile(src, 'more%d' % i, 'exec'), ns); print('=== [more cell %d] %.0fs' % (i, time.time() - t), flush=True)
print(ns['more_table'].to_string())
for i, src in enumerate([s for k, s in cells_of('app_cells.py') if k == 'code']):
    t = time.time()
    if 'ipywidgets' in src:
        continue
    r = exec(compile(src, 'app%d' % i, 'exec'), ns)
    if 'side_by_side' in src: print(ns['pd'].DataFrame(ns['side_by_side'], index=range(1, 6)).to_string())
    print('=== [app cell %d] %.0fs' % (i, time.time() - t), flush=True)
