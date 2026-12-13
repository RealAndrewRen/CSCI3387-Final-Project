# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Does averaging our best like model (XGBoost, all features + content risk) with B6 (Claude Code's own model,
built without the test-row features) beat either alone? Pre-specified 50/50 average of within-test ranks; no tuning,
so the test set is used once. Labels come from Food.com's raw ratings (4-5 stars = liked).
usage: python exp_blend_b6.py"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
B6 = os.path.join(ROOT, '..', 'claude_single_prompt')
RAW = os.path.expanduser('~/.cache/kagglehub/datasets/shuyangli94/food-com-recipes-and-user-interactions/versions/2/RAW_interactions.csv')

test = pd.read_csv(os.path.join(B6, 'test.csv'))
raw = pd.read_csv(RAW, usecols=['user_id', 'recipe_id', 'date', 'rating'])
lab = test.merge(raw.drop_duplicates(['user_id', 'recipe_id', 'date']), on=['user_id', 'recipe_id', 'date'], how='left')
assert len(lab) == len(test) and lab['rating'].notna().all()
y = (lab['rating'].values >= 4).astype(int)
u = test['user_id'].values

risk = np.load(os.path.join(ROOT, 'results', 'dev_work', 'risk_test_preds.npy'))   # base, base_risk, all, all_risk, cat, cat_risk
preds = {'ours: all features + content risk': risk[3]}
for f, k in [('predictions_no_target_rows.csv', 'B6 without test-row features'), ('predictions.csv', 'B6')]:
    c = pd.read_csv(os.path.join(B6, f))
    p = np.full(len(test), np.nan)
    p[c['row_id'].values] = c[[x for x in c.columns if x != 'row_id'][0]].values
    p[np.isnan(p)] = np.nanmedian(p)
    preds[k] = p
r = lambda p: rankdata(p) / len(p)
preds['50/50 average: ours + B6 without test-row features'] = (r(preds['ours: all features + content risk']) +
                                                               r(preds['B6 without test-row features'])) / 2


def per_user(p):
    df = pd.DataFrame(dict(u=u, y=y, p=p))
    return pd.Series({k: roc_auc_score(g['y'], g['p']) for k, g in df.groupby('u') if 0 < g['y'].sum() < len(g)})


pu = {k: per_user(p) for k, p in preds.items()}
base = pu['ours: all features + content risk']
rng = np.random.default_rng(0)
out = {}
for k, p in preds.items():
    d = (pu[k] - base).values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out[k] = dict(pooled=roc_auc_score(y, p), per_user=pu[k].mean(), users=len(pu[k]),
                  vs_ours=[d.mean(), *np.percentile(bs, [2.5, 97.5])])
    print('%-52s pooled %.4f  per-user %.4f  vs ours %+.4f [%+.4f, %+.4f]' % (k, out[k]['pooled'], out[k]['per_user'], *out[k]['vs_ours']))
json.dump(out, open(os.path.join(ROOT, 'results', 'exp_blend_b6.json'), 'w'), indent=1)
