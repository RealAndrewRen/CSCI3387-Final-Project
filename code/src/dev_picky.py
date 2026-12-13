# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev test of the picky-users / MovieLens cell of limits_cells.py
import os, matplotlib; matplotlib.use('Agg')
from dev_env import load_env, cells_of, WORK
os.environ['KAGGLEHUB_CACHE'] = WORK
ns = load_env()
pref = [s for k, s in cells_of('pref_cells.py') if k == 'code']
for i in (1, 2): exec(pref[i], ns)
exec("import gc\nfrom sklearn.metrics import roc_auc_score\npref_fc, _ = foodcom(globals(), with_reviews=False)\nR_fc = pref_fc['ratings']\n"
     "pool_plus = pd.concat([R_fc.assign(rating=R_fc['rating'].astype(float)), hummus_interactions(globals(), R_fc)], ignore_index=True)\n"
     "S_app = make_split(pref_fc, 10, 11, 10, 60, pool_ratings=pool_plus)\npref_ar = allrecipes()\n"
     "S_ar = make_split(pref_ar, 10, 11, 10, 60, max_users=10000)", ns)
cell = [s for k, s in cells_of('limits_cells.py') if k == 'code' and 'def picky_rows' in s][0]
exec(cell, ns)
print(ns['picky_table'].set_index(['dataset', 'test users']).round(3).to_string())
