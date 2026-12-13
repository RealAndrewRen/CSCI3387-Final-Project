# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Push the numbers: liked-vs-disliked (pooled and per-user ROC AUC) and cook HR@10, Food.com.
Same users, split and targets as Milestone 2. 'M2 setting' = history is the first 10 ratings;
'rolling' = before each target the model also knows all of that user's earlier ratings (still leak-free)."""
import json, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRanker
from dev_env import load_env
import pref_lab, pref_data

t0 = time.time()
ns = load_env()
data, rv = pref_data.foodcom(ns, with_reviews=True)
R = data['ratings']
hummus = pref_data.hummus_interactions(ns, R)
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), hummus], ignore_index=True)
S = pref_lab.make_split(data, 10, 11, 10, 60, review_vec=rv, pool_ratings=pool_plus)
T = S['targ'].copy()
te, va = S['is_test'][T['u'].values], S['is_val'][T['u'].values]
y = T['y'].values
print('split ready %.0fs' % (time.time() - t0), flush=True)
res = {}

def save():
    json.dump(res, open('../results/exp_push.json', 'w'), indent=1, default=float)

# ------------------------------------------------------------------ feature blocks for target rows
base = pref_lab.pair_features(S, T['u'].values, T['item'].values, use_reviews=True)

# Armand's Milestone 2 features for the same (user, recipe) rows
m2 = pd.concat([ns['X_train_df'], ns['X_test_df']], ignore_index=True)
keys = pd.concat([ns['train'][['u', 'r']], ns['test'][['u', 'r']]], ignore_index=True)
m2 = m2.drop(columns=['user', 'y']).add_prefix('m2_')
m2['u'], m2['item'] = keys['u'].values, keys['r'].values
m2 = m2.drop_duplicates(['u', 'item'])
M2 = T[['u', 'item']].merge(m2, on=['u', 'item'], how='left').drop(columns=['u', 'item'])
print('M2 rows matched: %.1f%%' % (100 * M2.notna().all(axis=1).mean()), flush=True)

# author features: did the user rate this contributor in their history, and how popular is the contributor
contrib = ns['contributor']
auth_id, auth_codes = pd.factorize(contrib)
ex_users = set(S['hist']['user'])
pool = pool_plus[~pool_plus['user'].isin(ex_users)]
a_pool_n = np.bincount(auth_id[pool['item'].values], minlength=len(auth_codes)).astype(float)
stars = pool['rating'].notna().values
a_pool_rated = np.bincount(auth_id[pool['item'].values], weights=stars, minlength=len(auth_codes))
a_pool_liked = np.bincount(auth_id[pool['item'].values], weights=(pool['rating'] >= 4).values, minlength=len(auth_codes))
H = S['hist']
UA_all = sparse.csr_matrix((np.ones(len(H)), (H['u'], auth_id[H['item'].values])), shape=(S['n_u'] + 1, len(auth_codes)))
UA_like = sparse.csr_matrix(((H['y'] == 1).astype(float), (H['u'], auth_id[H['item'].values])), shape=(S['n_u'] + 1, len(auth_codes)))
def author_feats(u, r):
    a = auth_id[np.asarray(r)]
    u = np.asarray(u)
    return pd.DataFrame({'a_hist_n': np.asarray(UA_all[u, a]).ravel(), 'a_hist_liked': np.asarray(UA_like[u, a]).ravel(),
                         'a_pool_log_n': np.log1p(a_pool_n[a]),
                         'a_pool_like_rate': (a_pool_liked[a] + 10 * S['prior']) / (a_pool_rated[a] + 10)})
AU = author_feats(T['u'].values, T['item'].values)

# review language: the user's own history reviews and what pool users wrote about the recipe (100-d LSA each)
UREV = pd.DataFrame(S['p_rev_like'][T['u'].values], columns=['urev%d' % i for i in range(100)])
IREV = pd.DataFrame(S['item_rev'][T['item'].values], columns=['irev%d' % i for i in range(100)])

# rolling history: everything the user rated before this target
Rs = R.sort_values(['user', 'date'], kind='stable').copy()
Rs['rank'] = Rs.groupby('user').cumcount()
Rs['dis'] = (Rs['rating'] <= 3).astype(float)
Rs['five'] = (Rs['rating'] == 5).astype(float)
g = Rs.groupby('user')
Rs['r_n'] = Rs['rank']
Rs['r_mean'] = (g['rating'].cumsum() - Rs['rating']) / Rs['rank'].replace(0, np.nan)
Rs['r_frac_dis'] = (g['dis'].cumsum() - Rs['dis']) / Rs['rank'].replace(0, np.nan)
Rs['r_frac5'] = (g['five'].cumsum() - Rs['five']) / Rs['rank'].replace(0, np.nan)
prev = g['rating'].shift(1)
Rs['r_last1'] = prev
Rs['r_last3'] = prev.groupby(Rs['user']).transform(lambda s: s.rolling(3, min_periods=1).mean())
Rs['r_last10_dis'] = g['dis'].shift(1).groupby(Rs['user']).transform(lambda s: s.rolling(10, min_periods=1).mean())
dts = pd.to_datetime(Rs['date'])
Rs['r_days_since_prev'] = (dts - dts.groupby(Rs['user']).shift(1)).dt.days
ROLL = T[['user', 'rank']].merge(Rs[['user', 'rank', 'r_n', 'r_mean', 'r_frac_dis', 'r_frac5', 'r_last1', 'r_last3',
                                     'r_last10_dis', 'r_days_since_prev']], on=['user', 'rank'], how='left').drop(columns=['user', 'rank'])
print('features ready %.0fs' % (time.time() - t0), flush=True)

# ------------------------------------------------------------------ liked vs disliked
def fit_eval(name, X, params=None):
    p = dict(n_estimators=1000, learning_rate=0.1, max_depth=6, reg_lambda=10.0, tree_method='hist',
             random_state=67, early_stopping_rounds=50, eval_metric='auc')
    p.update(params or {})
    X = X.reset_index(drop=True)
    tr = ~te
    m = XGBClassifier(objective='binary:logistic', **p)
    m.fit(X[tr & ~va], y[tr & ~va], eval_set=[(X[tr & va], y[tr & va])], verbose=False)
    pr = m.predict_proba(X[te])[:, 1]
    out = {'pooled_auc': roc_auc_score(y[te], pr), 'per_user_auc': pref_lab.user_auc(T['u'].values[te], y[te], pr),
           'trees': int(m.best_iteration + 1), 'n_features': X.shape[1]}
    res['like: ' + name] = out
    print('LIKE %-58s pooled %.4f  per-user %.4f  (%d feats, %d trees, %.0fs)' % (
        name, out['pooled_auc'], out['per_user_auc'], X.shape[1], out['trees'], time.time() - t0), flush=True)
    save()
    return m, pr

fit_eval('Armand M2 features (reference)', M2)
fit_eval('our pipeline features (+HUMMUS pool, reviews)', base)
fit_eval('M2 + ours', pd.concat([M2, base], axis=1))
fit_eval('M2 + ours + authors', pd.concat([M2, base, AU], axis=1))
fit_eval('M2 + ours + authors + review LSA', pd.concat([M2, base, AU, UREV, IREV], axis=1))
tuned = dict(n_estimators=5000, learning_rate=0.03, max_depth=8, min_child_weight=5, subsample=0.8,
             colsample_bytree=0.6, reg_lambda=10.0, early_stopping_rounds=150)
fit_eval('  same, tuned XGBoost', pd.concat([M2, base, AU, UREV, IREV], axis=1), tuned)
fit_eval('ROLLING: M2 + ours + authors + rolling stats', pd.concat([M2, base, AU, ROLL], axis=1))
fit_eval('ROLLING: + review LSA, tuned', pd.concat([M2, base, AU, ROLL, UREV, IREV], axis=1), tuned)

# ------------------------------------------------------------------ would they cook it? (HR@10)
rng = np.random.default_rng(42)
tr_rows = T[~te]
nu, nr = pref_lab.sample_negatives(S, np.repeat(tr_rows['u'].values, 6), 1, rng, 'uniform')
cu = np.r_[tr_rows['u'].values, nu]; cr = np.r_[tr_rows['item'].values, nr]
cy = np.r_[np.ones(len(tr_rows)), np.zeros(len(nu))]
cval = S['is_val'][cu]
test_users = np.flatnonzero(S['is_test'])
pos = T[te]
evals = {how: pref_lab.sample_negatives(S, test_users, 99, np.random.default_rng(7 if how == 'uniform' else 8), how)
         for how in ['uniform', 'popular']}
def cook_X(u, r, with_auth):
    X = pref_lab.pair_features(S, u, r, use_reviews=True)
    return pd.concat([X, author_feats(u, r)], axis=1) if with_auth else X

def cook_eval(name, scorer):
    out = {}
    ps = scorer(pos['u'].values, pos['item'].values)
    for how, (eu, er) in evals.items():
        out['hr10_' + how], out['ndcg10_' + how] = pref_lab.hit_ndcg(pos['u'].values, ps, eu, scorer(eu, er))
    res['cook: ' + name] = out
    print('COOK %-58s HR@10 %.4f  pop-matched %.4f  (%.0fs)' % (name, out['hr10_uniform'], out['hr10_popular'], time.time() - t0), flush=True)
    save()

for with_auth in [False, True]:
    Xc = cook_X(cu, cr, with_auth)
    neg_ratio = 3 if not with_auth else 6
    m = XGBClassifier(objective='binary:logistic', **pref_lab.XGB)
    m.fit(Xc[~cval], cy[~cval], eval_set=[(Xc[cval], cy[cval])], verbose=False)
    cook_eval('classifier%s, 6 negatives' % (' + authors' if with_auth else ''),
              lambda u, r, m=m, a=with_auth: m.predict_proba(cook_X(u, r, a))[:, 1])
# learning to rank: groups = users
order = np.argsort(cu, kind='stable')
Xr = cook_X(cu[order], cr[order], True)
qid, yr, vr = cu[order], cy[order], cval[order]
rk = XGBRanker(objective='rank:pairwise', n_estimators=1000, learning_rate=0.1, max_depth=6, reg_lambda=10.0,
               tree_method='hist', random_state=67, early_stopping_rounds=50, eval_metric='ndcg@10')
rk.fit(Xr[~vr], yr[~vr], qid=qid[~vr], eval_set=[(Xr[vr], yr[vr])], eval_qid=[qid[vr]], verbose=False)
cook_eval('XGBRanker (pairwise) + authors', lambda u, r: rk.predict(cook_X(u, r, True)))
# ensemble with the hybrid factorization (rank average)
_, bpr = pref_lab.run_bpr(data, S, hybrid=True, return_scorer=True, verbose=False)
from scipy.stats import rankdata
def ens(u, r):
    a = rk.predict(cook_X(u, r, True)); b = bpr(np.asarray(u), np.asarray(r))
    return rankdata(a) / len(a) + 0.5 * rankdata(b) / len(b)
# rank within the whole eval set needs a common scale: compute over positives+negatives together
def ens_eval(name, wb):
    out = {}
    for how, (eu, er) in evals.items():
        uu = np.r_[pos['u'].values, eu]; rr = np.r_[pos['item'].values, er]
        a = rk.predict(cook_X(uu, rr, True)); b = bpr(uu, rr)
        s = rankdata(a) / len(a) + wb * rankdata(b) / len(b)
        out['hr10_' + how], out['ndcg10_' + how] = pref_lab.hit_ndcg(pos['u'].values, s[:len(pos)], eu, s[len(pos):])
    res['cook: ' + name] = out
    print('COOK %-58s HR@10 %.4f  pop-matched %.4f  (%.0fs)' % (name, out['hr10_uniform'], out['hr10_popular'], time.time() - t0), flush=True)
    save()
for wb in [0.25, 0.5, 1.0]:
    ens_eval('ranker + %.2f x hybrid factorization (rank average)' % wb, wb)
