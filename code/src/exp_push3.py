# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Second push, ROLLING setting (before each target the model knows all of the user's earlier ratings and the date).
Liked vs disliked: pooled ROC AUC on the same test rows as Milestone 2.
Cook: each test positive ranked against 99 recipes that EXISTED on the target's date (honest time-aware protocol)."""
import json, os, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from dev_env import load_env
import pref_lab, pref_data

t0 = time.time()
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
hummus = pref_data.hummus_interactions(ns, R)
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), hummus], ignore_index=True)
S = pref_lab.make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
n_items = S['n_items']
day = lambda d: pd.to_datetime(d).values.astype('datetime64[D]').astype(np.int64)
res = {}
def save():
    json.dump(res, open('../results/exp_push3.json', 'w'), indent=1, default=float)

# ---- every rating of every example user, in time order, with rank and day
ex_users = np.sort(S['hist']['user'].unique())
uidx = pd.Series(np.arange(len(ex_users)), index=ex_users)
E = R[R['user'].isin(ex_users)].sort_values(['user', 'date'], kind='stable').copy()
E['rank'] = E.groupby('user').cumcount()
E['u'] = uidx[E['user']].values
E['y'] = (E['rating'] >= 4).astype(int)
E['day'] = day(E['date'])
E = E.reset_index(drop=True)
is_test = S['is_test']; is_val = S['is_val']

# ---- pool (other users) by item and day, for time-local popularity
ex_set = set(ex_users)
pool = pool_plus[~pool_plus['user'].isin(ex_set)]
pday = day(pool['date']); d0 = pday.min()
key_all = np.sort(pool['item'].values.astype(np.int64) * 100000 + (pday - d0))
rated = pool['rating'].notna().values
key_rated = np.sort(pool['item'].values[rated].astype(np.int64) * 100000 + (pday[rated] - d0))
liked = (pool['rating'] >= 4).values
key_liked = np.sort(pool['item'].values[liked].astype(np.int64) * 100000 + (pday[liked] - d0))
def count_between(keys, r, lo, hi):              # pool events of recipe r with day in [lo, hi)
    base = np.asarray(r).astype(np.int64) * 100000 - d0
    return np.searchsorted(keys, base + hi) - np.searchsorted(keys, base + lo)

# recipe submission day (from RAW_recipes) = when it became available
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = day(raw.loc[ns['recipes']['id'], 'submitted'].values)

contrib = ns['contributor']
auth_id, auth_codes = pd.factorize(contrib)

# ---- per-target rolling features (shared by both tasks)
def rolling_user_stats(rows):
    g = E.groupby('u')
    dis = (E['rating'] <= 3).astype(float); five = (E['rating'] == 5).astype(float)
    E_ = E.assign(dis=dis, five=five)
    n = E_['rank'].replace(0, np.nan)
    st = pd.DataFrame({'u': E_['u'], 'rank': E_['rank'], 'r_n': E_['rank'],
                       'r_mean': (g['rating'].cumsum() - E_['rating']) / n,
                       'r_frac_dis': (E_.groupby('u')['dis'].cumsum() - dis) / n,
                       'r_frac5': (E_.groupby('u')['five'].cumsum() - five) / n})
    prev = g['rating'].shift(1)
    st['r_last1'] = prev
    st['r_last3'] = prev.groupby(E_['u']).transform(lambda s: s.rolling(3, min_periods=1).mean())
    st['r_last10_dis'] = (E_.groupby('u')['dis'].shift(1)).groupby(E_['u']).transform(lambda s: s.rolling(10, min_periods=1).mean())
    st['r_days_since_prev'] = E_['day'] - g['day'].shift(1)
    return rows[['u', 'rank']].merge(st, on=['u', 'rank'], how='left').drop(columns=['u', 'rank'])

ustart = E.drop_duplicates('u').set_index('u').index           # E is sorted by user, then rank
first_row = pd.Series(E.index.values, index=E['u'].values).groupby(level=0).min().reindex(range(S['n_u'])).values

def prior_pairs(pu, pk, last=None):
    """(pair, E-row) index pairs for each pair's earlier ratings (all of them, or only the last `last`)"""
    t = pk if last is None else np.minimum(pk, last)
    rows = np.repeat(np.arange(len(pu)), t)
    offs = np.arange(t.sum()) - np.repeat(np.cumsum(t) - t, t)
    cols = np.repeat(first_row[pu] + (pk - t), t) + offs
    return rows, cols

def rolling_taste(rows_u, rows_rank, cand):
    """Similarity of each candidate to the user's earlier liked / disliked recipes (all ratings before `rank`) and
    to the last 3 recipes they rated; plus how often they rated (and liked) the candidate's author before."""
    rows_u, rows_rank, cand = np.asarray(rows_u), np.asarray(rows_rank), np.asarray(cand)
    pkey, pidx = np.unique(rows_u.astype(np.int64) * 1000 + rows_rank, return_inverse=True)
    pu, pk = (pkey // 1000).astype(int), (pkey % 1000).astype(int)
    rows, cols = prior_pairs(pu, pk)
    items, ys = E['item'].values[cols], E['y'].values[cols]
    r3, c3 = prior_pairs(pu, pk, last=3)
    out = {}
    for name, M in [('tag', S['tags_t']), ('ing', S['ingr_t'])]:
        for tag, rr, cc, w in [('like', rows, items, (ys == 1).astype(float)), ('dis', rows, items, (ys == 0).astype(float)),
                               ('last3', r3, E['item'].values[c3], np.ones(len(r3)))]:
            P = sparse.csr_matrix((w, (rr, cc)), shape=(len(pkey), n_items))
            prof = normalize(P @ M).tocsr()
            vals = np.zeros(len(cand))
            for c0 in range(0, len(cand), 100000):        # in chunks to bound memory
                sl = slice(c0, c0 + 100000)
                vals[sl] = np.asarray(prof[pidx[sl]].multiply(M[cand[sl]]).sum(axis=1)).ravel()
            out['rt_%s_%s' % (name, tag)] = vals
    PA = sparse.csr_matrix((np.ones(len(rows)), (rows, auth_id[items])), shape=(len(pkey), len(auth_codes)))
    PAL = sparse.csr_matrix(((ys == 1).astype(float), (rows, auth_id[items])), shape=(len(pkey), len(auth_codes)))
    a = auth_id[cand]
    out['ra_n'] = np.asarray(PA[pidx, a]).ravel()
    out['ra_liked'] = np.asarray(PAL[pidx, a]).ravel()
    return pd.DataFrame(out)

def time_feats(r, tday):
    r = np.asarray(r); tday = np.asarray(tday)
    n_past = count_between(key_all, r, -10**6, tday - d0 + 0)
    n180 = count_between(key_all, r, tday - d0 - 180, tday - d0)
    rated_past = count_between(key_rated, r, -10**6, tday - d0)
    liked_past = count_between(key_liked, r, -10**6, tday - d0)
    return pd.DataFrame({'t_recipe_age': tday - sub_day[r], 't_pop_past_log': np.log1p(n_past), 't_pop_180_log': np.log1p(n180),
                         't_like_rate_past': (liked_past + 10 * S['prior']) / (rated_past + 10)})

print('setup %.0fs' % (time.time() - t0), flush=True)

# ================================================================ liked vs disliked, rolling
T = E[(E['rank'] >= 10) & (E['rank'] < 60)].reset_index(drop=True)            # same rows as Milestone 2's targets
te = is_test[T['u'].values]; va = is_val[T['u'].values]
m2 = pd.concat([ns['X_train_df'], ns['X_test_df']], ignore_index=True)
keys = pd.concat([ns['train'][['u', 'r']], ns['test'][['u', 'r']]], ignore_index=True)
m2 = m2.drop(columns=['user', 'y']).add_prefix('m2_'); m2['u'], m2['item'] = keys['u'].values, keys['r'].values
m2 = m2.drop_duplicates(['u', 'item'])
def like_X(rows):
    X = [rows[['u', 'item']].merge(m2, on=['u', 'item'], how='left').drop(columns=['u', 'item']),
         pref_lab.pair_features(S, rows['u'].values, rows['item'].values, use_reviews=False),
         rolling_user_stats(rows)]
    return X
base_blocks = like_X(T)
TT = rolling_taste(T['u'].values, T['rank'].values, T['item'].values)
TF = time_feats(T['item'].values, T['day'].values)
print('like features %.0fs' % (time.time() - t0), flush=True)

tuned = dict(n_estimators=5000, learning_rate=0.03, max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.6,
             reg_lambda=10.0, tree_method='hist', random_state=67, early_stopping_rounds=150, eval_metric='auc')
def like_eval(name, X, tr_mask=None, Xtr=None, ytr=None, vtr=None):
    X = X.reset_index(drop=True)
    m = XGBClassifier(objective='binary:logistic', **tuned)
    if Xtr is None:
        tr = ~te
        m.fit(X[tr & ~va], T['y'].values[tr & ~va], eval_set=[(X[tr & va], T['y'].values[tr & va])], verbose=False)
    else:
        m.fit(Xtr[~vtr], ytr[~vtr], eval_set=[(Xtr[vtr], ytr[vtr])], verbose=False)
    p = m.predict_proba(X[te])[:, 1]
    res['like rolling: ' + name] = {'pooled_auc': roc_auc_score(T['y'].values[te], p),
                                    'per_user_auc': pref_lab.user_auc(T['u'].values[te], T['y'].values[te], p)}
    print('LIKE %-55s pooled %.4f  per-user %.4f  (%.0fs)' % (name, res['like rolling: ' + name]['pooled_auc'],
          res['like rolling: ' + name]['per_user_auc'], time.time() - t0), flush=True)
    save()


# ---- recipe and author quality from ALL other users' ratings made before the target's day (time-honest)
rday = day(R['date']); r0 = rday.min()
def keys_for(mask, item_arr):
    return np.sort(item_arr[mask].astype(np.int64) * 100000 + (rday[mask] - r0))
allk = keys_for(np.ones(len(R), bool), R['item'].values)
likek = keys_for((R['rating'] >= 4).values, R['item'].values)
a_items = auth_id[R['item'].values]
alla = keys_for(np.ones(len(R), bool), a_items)
likea = keys_for((R['rating'] >= 4).values, a_items)
def before(keys, ids, tday, window=None):
    base = np.asarray(ids).astype(np.int64) * 100000 - r0
    hi = np.searchsorted(keys, base + np.asarray(tday))
    lo = np.searchsorted(keys, base + (np.asarray(tday) - window if window else -10**6))
    return hi - lo
prior_all = (R['rating'] >= 4).mean()
def quality_feats(rows):
    r, t = rows['item'].values, rows['day'].values
    a = auth_id[r]
    n, l = before(allk, r, t), before(likek, r, t)
    n1, l1 = before(allk, r, t, 365), before(likek, r, t, 365)
    na, la = before(alla, a, t), before(likea, a, t)
    return pd.DataFrame({'q_all_n_log': np.log1p(n), 'q_all_like_rate': (l + 10 * prior_all) / (n + 10),
                         'q_year_like_rate': (l1 + 10 * prior_all) / (n1 + 10), 'q_author_n_log': np.log1p(na),
                         'q_author_like_rate': (la + 10 * prior_all) / (na + 10)})
ew = E.groupby('u')['rating'].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=1).mean())
E['r_ewm'] = ew
def ewm_feat(rows):
    return rows[['u', 'rank']].merge(E[['u', 'rank', 'r_ewm']], on=['u', 'rank'], how='left')[['r_ewm']]
X0 = pd.concat(base_blocks, axis=1)
best = pd.concat([X0, TT, TF], axis=1)
like_eval('previous best (rolling stats, taste, authors, time)', best)
like_eval('+ quality from all users before that day', pd.concat([best, quality_feats(T)], axis=1))
like_eval('+ quality + recent-weighted user mean', pd.concat([best, quality_feats(T), ewm_feat(T)], axis=1))
deep = dict(tuned, max_depth=10, learning_rate=0.02, min_child_weight=10, colsample_bytree=0.5, n_estimators=8000, early_stopping_rounds=300)
tuned.update(deep)
like_eval('  same, deeper and slower XGBoost', pd.concat([best, quality_feats(T), ewm_feat(T)], axis=1))
