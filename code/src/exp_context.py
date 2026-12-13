# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task C4 (does the setting change what people expect?), within Food.com since we have no restaurant data. Context
features are added to the improved XGBoost (V2 of exp_xgb.py: same rows, split, settings and 5 seeds):
  - the kind of dish: the user's mean stars over their first 10 recipes of the same category (irkaal's crawl) and how
    many there were; how generous raters are with that category (like rate in the target-free pool)
  - the season: whether the recipe has a holiday or season tag, and whether the rating falls in that season
  - the weekday and month of the rating
Also describes like rates by category and in versus out of season. usage: python exp_context.py
(after exp_xgb.py, whose feature cache it reads; writes ../results/exp_context.json)"""
import json, os, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from dev_env import load_env, ROOT
from pref_data import kaggle_file

T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
OUT = os.path.join(ROOT, 'results', 'exp_context.json')
ns = load_env()
train, test, fit_idx, val_idx = ns['train'], ns['test'], ns['fit_idx'], ns['val_idx']
Xtr0, Xte0 = ns['X_train_df'], ns['X_test_df']
m2_cols = [c for c in Xtr0.columns if c not in ('user', 'y')]
F = pd.read_parquet(os.path.join(ROOT, 'results', 'dev_work', 'xgb_features.parquet'))
Ftr = F[F['_split'] == 'train'].drop(columns='_split').reset_index(drop=True)
Fte = F[F['_split'] == 'test'].drop(columns='_split').reset_index(drop=True)
clean = ['pop_like_rate_clean', 'pop_log_count_clean']
hist_cols = [c for c in Ftr.columns if not c.startswith('roll_') and c not in clean]
v2_cols = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean + hist_cols
y_tr, y_te = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)

# context
ids = ns['recipes']['id'].values
ir = pd.read_parquet(kaggle_file('irkaal/foodcom-recipes-and-reviews', 'recipes.parquet'), columns=['RecipeId', 'RecipeCategory'])
ir = ir.dropna(subset=['RecipeId']).drop_duplicates('RecipeId')
cat = ir.set_index(ir['RecipeId'].astype(int))['RecipeCategory'].reindex(ids).fillna('unknown').values
cat_id = pd.factorize(cat)[0]
SEASON = {'christmas': [12], 'thanksgiving': [11], 'halloween': [10], 'easter': [3, 4], 'valentines-day': [2],
          'st-patricks-day': [3], '4th-of-july': [7], 'new-years': [12, 1], 'hanukkah': [12], 'passover': [3, 4],
          'summer': [6, 7, 8], 'winter': [12, 1, 2], 'spring': [3, 4, 5], 'fall': [9, 10, 11]}
months = [set() for _ in range(len(ids))]
for r, tags in enumerate(ns['tag_lists']):
    for t in tags:
        if t in SEASON:
            months[r] |= set(SEASON[t])
seasonal = np.array([bool(m) for m in months])
pool = ns['pop_ratings'].drop(index=train.index)
c_cnt = np.bincount(cat_id[pool['r'].values], minlength=cat_id.max() + 1).astype(float)
c_like = np.bincount(cat_id[pool['r'].values], (pool['y'].values == 1).astype(float), minlength=cat_id.max() + 1)
prior = (pool['y'].values == 1).mean()
hist = ns['user_ratings'][ns['user_ratings']['rank'] < ns['k']]
hc = pd.DataFrame({'u': hist['u'].values, 'c': cat_id[hist['r'].values], 's': hist['rating'].values})
hc_mean = hc.groupby(['u', 'c'])['s'].mean()
hc_n = hc.groupby(['u', 'c']).size()


def ctx(df):
    u, r = df['u'].values, df['r'].values
    d = pd.to_datetime(df['date'].values)
    key = pd.MultiIndex.from_arrays([u, cat_id[r]])
    X = pd.DataFrame({'ctx_same_cat_mean': hc_mean.reindex(key).values, 'ctx_same_cat_n': hc_n.reindex(key).fillna(0).values,
                      'ctx_cat_like_rate': (c_like[cat_id[r]] + 10 * prior) / (c_cnt[cat_id[r]] + 10),
                      'ctx_seasonal': seasonal[r].astype(float),
                      'ctx_in_season': np.array([m in months[x] for m, x in zip(d.month, r)], float),
                      'ctx_month': d.month.values.astype(float), 'ctx_weekday': d.weekday.values.astype(float)})
    return X.astype(np.float32)


Ctr, Cte = ctx(train), ctx(test)
XTR = pd.concat([Xtr0[m2_cols].reset_index(drop=True), Ftr, Ctr], axis=1)
XTE = pd.concat([Xte0[m2_cols].reset_index(drop=True), Fte, Cte], axis=1)
ctx_cols = list(Ctr.columns)

# descriptive: is the like rate different by kind of dish and season? (test ratings)
tr_cat = pd.Series(y_te).groupby(cat[test['r'].values]).agg(['mean', 'size']).sort_values('size', ascending=False)
desc = {'like rate by category (test ratings, 8 largest)': tr_cat.head(8).round(3).to_dict('index'),
        'seasonal recipes, in season': float(y_te[(Cte['ctx_seasonal'] == 1).values & (Cte['ctx_in_season'] == 1).values].mean()),
        'seasonal recipes, out of season': float(y_te[(Cte['ctx_seasonal'] == 1).values & (Cte['ctx_in_season'] == 0).values].mean()),
        'n seasonal in / out': [int(((Cte['ctx_seasonal'] == 1) & (Cte['ctx_in_season'] == 1)).sum()),
                                int(((Cte['ctx_seasonal'] == 1) & (Cte['ctx_in_season'] == 0)).sum())],
        'like rate by weekday': pd.Series(y_te).groupby(Cte['ctx_weekday'].values).mean().round(3).to_dict()}
log(json.dumps(desc, indent=1, default=float))

P = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
         reg_lambda=30.0, reg_alpha=0.0)


def user_auc(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return float(((g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))).mean())


def run(cols):
    m = XGBClassifier(n_estimators=3000, random_state=67, eval_metric='auc', early_stopping_rounds=100, n_jobs=16, **P)
    m.fit(XTR.iloc[fit_idx][cols], y_tr[fit_idx], eval_set=[(XTR.iloc[val_idx][cols], y_tr[val_idx])], verbose=False)
    k = m.best_iteration + 1
    tp = np.mean([XGBClassifier(n_estimators=k, random_state=s, n_jobs=16, **P).fit(XTR[cols], y_tr).predict_proba(XTE[cols])[:, 1]
                  for s in [67, 1, 2, 3, 4]], axis=0)
    return dict(val_auc=float(m.best_score), trees=k, test_auc=float(roc_auc_score(y_te, tp)),
                test_user_auc=user_auc(test['u'].values, y_te, tp)), tp


res = {'describe': desc}
r2, p2 = run(v2_cols)
rc, pc = run(v2_cols + ctx_cols)
u = test['u'].values
users = np.unique(u)
pos = pd.Series(np.arange(len(u))).groupby(u).apply(np.array).reindex(users).values
rng = np.random.default_rng(0)
boot = []
for _ in range(500):
    idx = np.concatenate(pos[rng.integers(0, len(users), len(users))])
    boot.append(roc_auc_score(y_te[idx], pc[idx]) - roc_auc_score(y_te[idx], p2[idx]))
res.update(v2=r2, v2_context=rc, diff=float(rc['test_auc'] - r2['test_auc']),
           diff_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
single = {}
for c in ctx_cols:
    x = XTR.iloc[val_idx][c].fillna(XTR[c].median()).values
    a = roc_auc_score(y_tr[val_idx], x)
    single[c] = float(max(a, 1 - a))
res['single_val_auc'] = single
log('V2 %s\nV2 + context %s\ndiff %+.4f %s\nsingle %s' % (r2, rc, res['diff'], np.round(res['diff_ci'], 4), single))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
