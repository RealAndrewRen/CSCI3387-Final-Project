# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A later test period from another crawl: HUMMUS (Bolz et al. 2023) holds star ratings from 2019-2022, after our
Food.com data ends (2018-12-20). The like models are trained exactly as in the notebook (Milestone 2's XGBoost, and the
improved XGBoost of data_cells.py) and scored on what the Milestone 2 users rated later on our recipes: 1-5 stars only
(HUMMUS's codes 6.0 and 2.5 are not stars), pairs they had not rated before. Their history is still their first 10
Food.com ratings. Reported for Milestone 2's test users and its training users separately (the latter's earlier
targets trained the models, but not these ratings).
usage: python exp_later.py   (writes ../results/exp_later.json)"""
import json, os, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dev_env import load_env, cells_of
from pref_data import kaggle_file
from exp_validate import wait_for_ram, user_auc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'exp_later.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
wait_for_ram()
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('data_cells.py') if k == 'code']
exec(code[0].split('m2_params')[0], ns)                 # imports and user_auc
drop = 'del xg_M_like, xg_M_dis, xg_LT, xg_AT, xg_new_tr, xg_new_te\n'
assert drop in code[2]
exec(code[2].replace(drop, ''), ns)                     # the improved XGBoost's features, keeping what xg_features needs
exec('from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score', ns)
src = code[3].split('def xg_threshold')[0]              # its model: validation fit, tree count
exec(src.split('xg_test_prob =')[0], ns)
P, trees = ns['xg_params'], ns['xg_trees']
from xgboost import XGBClassifier
models = [XGBClassifier(n_estimators=trees, random_state=s, **P).fit(ns['XG_tr'], ns['xg_ytr']) for s in [67, 1, 2, 3, 4]]
log('improved XGBoost refit (%d trees, 5 seeds)' % trees)

# HUMMUS ratings after our data ends, by Milestone 2 users on our recipes
hu = pd.read_csv(kaggle_file('raiyanahmed/hummus', 'pp_reviews.csv'), usecols=['member_id', 'recipe_id', 'rating', 'last_modified_date'])
hu['date'] = pd.to_datetime(hu['last_modified_date'], errors='coerce', utc=True).dt.tz_localize(None)
users, rr = ns['users'], ns['recipe_row']
uidx = pd.Series(np.arange(len(users)), index=users)
hu = hu[(hu['date'] > pd.Timestamp('2018-12-20')) & hu['rating'].isin([1.0, 2.0, 3.0, 4.0, 5.0]) &
        hu['member_id'].isin(uidx.index) & hu['recipe_id'].isin(rr.index)]
seen = set(zip(ns['ratings']['user_id'], ns['ratings']['recipe_id']))
hu = hu[[(a, b) not in seen for a, b in zip(hu['member_id'], hu['recipe_id'])]]
hu = hu.sort_values(['member_id', 'date'], kind='stable').drop_duplicates(['member_id', 'recipe_id'])
n_before = ns['ratings'].groupby('user_id').size()
L = pd.DataFrame({'u': uidx[hu['member_id']].values, 'r': rr[hu['recipe_id']].values, 'rating': hu['rating'].values,
                  'date': hu['date'].dt.strftime('%Y-%m-%d').values,
                  'y': np.where(hu['rating'].values >= 4, 1, -1)})
L['rank'] = n_before.reindex(hu['member_id']).values + L.groupby('u').cumcount().values
log('later ratings: %d by %d Milestone 2 users (%.1f%% disliked); %d by test users' % (
    len(L), L['u'].nunique(), 100 * (L['y'] == -1).mean(), ns['is_test'][L['u'].values].sum()))

X_m2 = ns['make_features'](L[['u', 'r', 'y']], leave_one_out=False)[ns['feature_cols']]
p_m2 = ns['final_model'].predict_proba(X_m2)[:, 1]
X_new = pd.concat([X_m2.reset_index(drop=True), ns['xg_features'](L)], axis=1)[ns['xg_cols']]
p_new = np.mean([m.predict_proba(X_new)[:, 1] for m in models], axis=0)
p_pop = X_m2['pop_like_rate'].values
y = (L['y'].values == 1).astype(int)
u = L['u'].values
res = {'n': int(len(L)), 'users': int(L['u'].nunique()), 'disliked_share': float(1 - y.mean()),
       'years': L['date'].str[:4].value_counts().sort_index().to_dict()}
for group, mask in [('all', np.ones(len(L), bool)), ('test users', ns['is_test'][u]), ('training users', ~ns['is_test'][u])]:
    row = {'n': int(mask.sum()), 'users_with_both': int(pd.DataFrame({'u': u[mask], 'y': y[mask]}).groupby('u')['y'].agg(lambda s: 0 < s.sum() < len(s)).sum())}
    for name, p in [('XGBoost (Milestone 2)', p_m2), ('XGBoost, improved', p_new), ('popularity', p_pop)]:
        row[name] = {'pooled_auc': float(roc_auc_score(y[mask], p[mask])), 'per_user_auc': user_auc(u[mask], y[mask], p[mask])}
    res[group] = row
    log(group, json.dumps(row, default=float))
# bootstrap the improved-minus-M2 difference over users (all later ratings)
users_l = np.unique(u)
pos = pd.Series(np.arange(len(u))).groupby(u).apply(np.array).reindex(users_l).values
rng = np.random.default_rng(0)
b = []
for _ in range(500):
    idx = np.concatenate(pos[rng.integers(0, len(users_l), len(users_l))])
    b.append(roc_auc_score(y[idx], p_new[idx]) - roc_auc_score(y[idx], p_m2[idx]))
res['diff_pooled'] = res['all']['XGBoost, improved']['pooled_auc'] - res['all']['XGBoost (Milestone 2)']['pooled_auc']
res['diff_pooled_ci'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
log('improved minus Milestone 2 on later ratings: %+.4f %s' % (res['diff_pooled'], np.round(res['diff_pooled_ci'], 4)))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
