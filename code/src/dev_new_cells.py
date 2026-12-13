# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Check the notebook cells added after the Milestone 2 feedback before the 2-hour rebuild (development script):
  1. the M4 variant with numbers in the prompt (m4_cells.py, its last 3 code cells), at the notebook's tiny sizes
     (n_ft_train=32, 3 test users) on the GPU, after the M4 cells it builds on;
  2. the learning curve and star regression (data_cells.py), on the Milestone 2 data;
  3. the evaluator cell (app_cells.py), with the app's split (= S_app), the saved bundle and the recommender's rules.
Exits with code 1 if any cell fails. usage: python dev_new_cells.py   (loads the Milestone 2 environment: run alone)"""
import os, sys, time, traceback
# M4 runs on the GPU at the notebook's tiny sizes (n_ft_train=32, 3 test users). Not on the CPU: nanochat's first
# forward pass on this laptop's CPU crashes Python (segmentation fault), while the same cells run on the GPU.
import numpy as np, pandas as pd
from dev_env import load_env, cells_of
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ok = True


def run(label, sources, ns):
    global ok
    for i, src in enumerate(sources):
        try:
            exec(src, ns)
        except Exception:
            ok = False
            log('FAILED: %s, cell %d' % (label, i))
            traceback.print_exc()
            return False
    log('%s: %d cells ran' % (label, len(sources)))
    return True


ns = load_env()
ns['display'] = lambda x: print(x if not hasattr(x, 'to_string') else x.to_string())
import matplotlib
matplotlib.use('Agg')

# 1. M4 cells at tiny sizes, then the numbers variant (the last 3 code cells)
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
if run('M4 set-up cells', m4[:2], ns):
    ns.update(n_ft_train=32, n_ft_val=64, n_m4_test_users=3, eval_every=1)    # the notebook's tiny sizes
    # code cells 2-9 (prompts ... bootstrap) are what the variant builds on. Cells 10-14 are older analysis cells
    # (plots, examples) that every full build has run; with only 3 test users some of their groups are empty.
    if run('M4 cells 2-9 (tiny sizes, GPU)', m4[2:10], ns):
        run('M4 numbers variant', m4[-3:], ns)
    if 'm4_table_numbers' in ns:
        print(ns['m4_table_numbers'].to_string())

# 2. learning curve and stars. In the notebook they run before the preference section's clean-up, so the Milestone 2
#    tables (X_fit, X_val) still exist; they define their own user_auc.
from sklearn.metrics import roc_auc_score
ns.update(roc_auc_score=roc_auc_score)
ns.pop('user_auc', None)
run('learning curve and stars', [s for k, s in cells_of('data_cells.py') if k == 'code'], ns)

# 3. the evaluator cell, with what the notebook has at that point
import exp_llm_baseline as X
import pref_data, ast
from pref_lab import make_split
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
ra, B = X.load_app()
# only what the notebook still has at that point: the preference section's clean-up dropped raw_ingredients, X_fit, ...
recipe_text = pd.read_csv(X.foodcom_file('RAW_recipes.csv'), usecols=['id', 'name', 'ingredients']).set_index('id').reindex(B['recipe_ids'])
env = dict(np=np, pd=pd, os=os, sys=sys, ast=ast, subprocess=__import__('subprocess'), display=ns['display'], ra=ra,
           app_bundle=B, S_app=make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus), recipe_text=recipe_text,
           **X.load_rules())
app = cells_of('app_cells.py')
i = next(j for j, (k, s) in enumerate(app) if k == 'code' and 'def taskx_requests' in s)
run('evaluator (taskx.py + its cell)', [app[i][1], app[i + 1][1]], env)
if 'taskx_table' in env:
    print(env['taskx_table'].round(3).T.to_string()); print(env['taskx_taste'].round(3).to_string())
log('all new cells ran' if ok else 'SOME CELLS FAILED')
sys.exit(0 if ok else 1)
