# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Does the improved XGBoost make better recipe recommendations? The recommender's ground-truth test (rec_eval_cells.py:
a pantry built around a recipe a test user rated later, minus two ingredients, a budget that covers them and the
recipe's time; where does the system rank it among everything the pantry allows?) with three preference terms:
none (w_like = 0), Milestone 2's XGBoost (as in the notebook) and the improved XGBoost of data_cells.py. The improved
model's time features are those of the moment of the request (the hidden rating's date and position), the same for
every candidate. Same 300 users, pantries and seeds as the notebook.
usage: python exp_rec_xgb.py   (writes ../results/exp_rec_xgb.json)"""
import json, os, time
import numpy as np, pandas as pd
from dev_env import load_env, cells_of
from exp_validate import wait_for_ram

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'exp_rec_xgb.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
wait_for_ram()
ns = load_env()
ns['display'] = lambda x: None
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients']).set_index('id')
ns['recipe_text'] = raw.loc[ns['recipes']['id'].values].reset_index()
for src in [s for k, s in cells_of('rec_cells.py') if k == 'code']:
    exec(src, ns)
code = [s for k, s in cells_of('data_cells.py') if k == 'code']
exec(code[0].split('m2_params')[0], ns)
drop = 'del xg_M_like, xg_M_dis, xg_LT, xg_AT, xg_new_tr, xg_new_te\n'
exec(code[2].replace(drop, ''), ns)
exec('from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score', ns)
exec(code[3].split('xg_test_prob =')[0], ns)
from xgboost import XGBClassifier
models = [XGBClassifier(n_estimators=ns['xg_trees'], random_state=s, **ns['xg_params']).fit(ns['XG_tr'], ns['xg_ytr'])
          for s in [67, 1, 2, 3, 4]]
log('recommender and improved XGBoost ready (%d trees x 5 seeds)' % ns['xg_trees'])


def pref_improved(date, rank):
    def f(u, cand):
        df = pd.DataFrame({'u': np.full(len(cand), u), 'r': cand, 'y': 0, 'date': date, 'rank': rank})
        X = pd.concat([ns['make_features'](df[['u', 'r', 'y']], leave_one_out=False)[ns['feature_cols']].reset_index(drop=True),
                       ns['xg_features'](df)], axis=1)[ns['xg_cols']]
        return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    return f


test, recipe_cols, is_staple, col_name, col_price = ns['test'], ns['recipe_cols'], ns['is_staple'], ns['col_name'], ns['col_price']
both = test.groupby('u')['y'].agg(lambda s: s.nunique() == 2)
rng = np.random.default_rng(3)
rows = []
for i, u in enumerate(rng.choice(both[both].index.values, 300, replace=False)):
    ex_u = test[test['u'] == u]
    for label, pool in [('liked', ex_u[ex_u['y'] == 1]), ('disliked', ex_u[ex_u['y'] == -1])]:
        j = rng.integers(len(pool))
        r, date, rank = pool['r'].values[j], pool['date'].values[j], pool['rank'].values[j]
        own = [c for c in recipe_cols[r] if not is_staple[c]]
        if len(own) < 4:
            continue
        drop_cols = set(rng.choice(own, 2, replace=False))
        pantry = {col_name[c]: None for c in own if c not in drop_cols}
        for name, w, fn in [('no preference term', 0.0, None), ('XGBoost (Milestone 2)', 1.0, None),
                            ('XGBoost, improved', 1.0, pref_improved(date, rank))]:
            res = ns['rank_recipes'](u, pantry, budget=col_price[list(drop_cols)].sum() + 0.01, max_minutes=ns['recipe_minutes'][r],
                                     w_like=w, pref_fn=fn)
            pos = np.flatnonzero(res['recipes'] == r) if res['feasible'] else []
            rows.append({'u': int(u), 'label': label, 'term': name, 'feasible': res['feasible'], 'rank': pos[0] + 1 if len(pos) else np.nan})
    if i % 50 == 0:
        log('%d users done' % (i + 1))
gt = pd.DataFrame(rows).dropna()
summary = gt.groupby(['term', 'label']).agg(requests=('rank', 'size'), median_rank=('rank', 'median'),
                                            top5=('rank', lambda s: (s <= 5).mean()), top1=('rank', lambda s: (s == 1).mean()))
pair = gt.pivot_table(index=['u', 'term'], columns='label', values='rank').dropna()
win = ((pair['liked'] < pair['disliked']) + 0.5 * (pair['liked'] == pair['disliked'])).groupby(level='term').mean()
# paired bootstrap over users: improved minus Milestone 2 in "liked above disliked"
W = ((pair['liked'] < pair['disliked']) + 0.5 * (pair['liked'] == pair['disliked'])).unstack('term').dropna()
d = (W['XGBoost, improved'] - W['XGBoost (Milestone 2)']).values
b = np.random.default_rng(0)
bs = [d[b.integers(0, len(d), len(d))].mean() for _ in range(2000)]
res = {'summary': summary.reset_index().to_dict('records'), 'liked_above_disliked': win.to_dict(), 'users_with_both': int(len(W)),
       'win_diff': float(d.mean()), 'win_diff_ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
log('\n' + summary.round(3).to_string())
log('liked recipe above the disliked one:', {k: round(v, 3) for k, v in win.items()}, '; improved - M2 %+.3f %s' % (
    res['win_diff'], np.round(res['win_diff_ci'], 3)))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
