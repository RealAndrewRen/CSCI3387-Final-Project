# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev test of the new sections (limits, choice, app) on top of the earlier ones (skips M4 training)
import time, sys, matplotlib; matplotlib.use('Agg')
import psutil
from dev_env import load_env, cells_of
proc = psutil.Process()
ns = load_env()
def show(x):
    print(x.data[:1500] if hasattr(x, 'data') else (x.to_string() if hasattr(x, 'to_string') else x))
ns['display'] = show
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for i in (0, 1, 2): exec(m4[i], ns)
for src in [s for k, s in cells_of('rec_cells.py') if k == 'code']: exec(src, ns)
pref = [s for k, s in cells_of('pref_cells.py') if k == 'code']
for i in (1, 2): exec(pref[i], ns)
exec("pref_fc, review_vec = foodcom(globals(), with_reviews=False)\npref_res = {}\n"
     "pref_res['Food.com, no reviews'], S_fc = run_experiment(pref_fc, 10, 11, 10, 60, use_reviews=False, label='nr', verbose=False)\n"
     "pref_ar = allrecipes()\nS_ar = make_split(pref_ar, 10, 11, 10, 60, max_users=10000)", ns)
more = [s for k, s in cells_of('more_cells.py') if k == 'code']
for i in (0, 1):
    exec(more[i], ns)
print('=== setup done, %.2f GB' % (proc.memory_info().rss / 1e9), flush=True)
for f in sys.argv[1:]:
    for i, src in enumerate([s for k, s in cells_of(f) if k == 'code']):
        t = time.time()
        r = exec(compile(src, '%s:%d' % (f, i), 'exec'), ns)
        last = src.strip().split('\n')[-1]
        if last and not last.startswith((' ', '#', 'del', 'print', 'display', 'plt', 'res_', 'if ', 'else', 'for ')) and '=' not in last and '(' not in last:
            try:
                print(eval(last, ns).to_string())
            except Exception as e:
                pass
        print('=== [%s cell %d] %.0fs  %.2f GB' % (f, i, time.time() - t, proc.memory_info().rss / 1e9), flush=True)
