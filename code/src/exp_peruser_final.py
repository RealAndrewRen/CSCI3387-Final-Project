# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Per-user ROC AUC, step 4: the main methods of exp_peruser_cv.py refit on EVERY training user (as the notebook does),
with the median tree count of their 5 cross-validation folds, 5 seeds, scored once on the test users against the
notebook's XGBoost (V2, 5 seeds). User-level bootstrap, 2,000 resamples.
usage: python exp_peruser_final.py"""
import ctypes, json, os, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
CV = json.load(open(os.path.join(ROOT, 'results', 'exp_peruser_cv.json')))
OUT = os.path.join(ROOT, 'results', 'exp_peruser_final.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
y_tr, y_te = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
m2_cols = [c for c in ns['X_train_df'].columns if c not in ('user', 'y')]
F0 = pd.read_parquet(os.path.join(WORK, 'xgb_features.parquet'))
F1 = pd.read_parquet(os.path.join(WORK, 'peruser_features.parquet'))
split = lambda F, s: F[F['_split'] == s].drop(columns='_split').reset_index(drop=True)
XTR = pd.concat([ns['X_train_df'][m2_cols].reset_index(drop=True), split(F0, 'train'), split(F1, 'train')], axis=1)
XTE = pd.concat([ns['X_test_df'][m2_cols].reset_index(drop=True), split(F0, 'test'), split(F1, 'test')], axis=1)
auth = pd.factorize(ns['contributor'])[0]
for X, d in ((XTR, train), (XTE, test)):
    X['r_id'], X['a_id'] = d['r'].values.astype(str), auth[d['r'].values].astype(str)
roll = [c for c in F0.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
V2 = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop + \
     [c for c in F0.columns if c not in roll + clean_pop + ['_split']]
ALL = V2 + [c for c in F1.columns if c != '_split']
UCOLS = [c for c in ALL if XTR.groupby(u_tr)[c].nunique(dropna=False).max() <= 1]
XP = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
          reg_lambda=30.0, reg_alpha=0.0, n_jobs=16)
LGB = dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
           reg_lambda=30.0, verbose=-1, n_jobs=16)
trees = {k: int(np.median(v['trees'])) for k, v in CV['cv'].items() if v.get('trees')}
SEEDS = (67, 1, 2, 3, 4)

Z = XTR[UCOLS].fillna(XTR[UCOLS].median())
mu, sd = Z.mean(), Z.std() + 1e-9
lr = LogisticRegression(C=1.0, max_iter=2000).fit((Z - mu) / sd, y_tr)
off_tr = lr.decision_function((Z - mu) / sd)
off_te = lr.decision_function((XTE[UCOLS].fillna(XTR[UCOLS].median()) - mu) / sd)


def fit(k, s):
    if k in ('base', 'all', 'offset'):
        cols = V2 if k == 'base' else ALL
        m = XGBClassifier(n_estimators=trees[k], random_state=s, **XP)
        m.fit(XTR[cols], y_tr, base_margin=off_tr if k == 'offset' else None)
        return m.predict(XTE[cols], output_margin=True, base_margin=off_te if k == 'offset' else None)
    if k == 'stars':
        return XGBRegressor(n_estimators=trees[k], random_state=s, **XP).fit(XTR[ALL], train['rating'].values).predict(XTE[ALL])
    if k == 'lgb':
        return lgb.LGBMClassifier(n_estimators=trees[k], random_state=s, **LGB).fit(XTR[ALL], y_tr).predict_proba(XTE[ALL])[:, 1]
    if k == 'cat':
        CB = ALL + ['r_id', 'a_id']
        pool = lambda X, y=None: Pool(X[CB], y, cat_features=[len(ALL), len(ALL) + 1])
        m = CatBoostClassifier(iterations=trees[k], learning_rate=0.08, depth=6, l2_leaf_reg=10, random_seed=s, thread_count=16, verbose=False)
        return m.fit(pool(XTR, y_tr)).predict_proba(pool(XTE))[:, 1]


def per_user(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


users = np.unique(u_te)
pos = pd.Series(np.arange(len(u_te))).groupby(u_te).apply(np.array).reindex(users).values


def compare(p, q, n=2000, seed=0):
    """test differences p - q: per-user (paired per user) and pooled, with user-level bootstrap intervals"""
    d = (per_user(u_te, y_te, p) - per_user(u_te, y_te, q)).reindex(users).values
    rng = np.random.default_rng(seed)
    bu, bp = [], []
    for _ in range(n):
        s = rng.integers(0, len(users), len(users))
        idx = np.concatenate(pos[s])
        bu.append(np.nanmean(d[s]))
        bp.append(roc_auc_score(y_te[idx], p[idx]) - roc_auc_score(y_te[idx], q[idx]))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(per_user=float(np.nanmean(d)), per_user_ci=ci(bu), pooled=float(roc_auc_score(y_te, p) - roc_auc_score(y_te, q)), pooled_ci=ci(bp))


v2x5 = np.load(os.path.join(WORK, 'xgb_test_preds.npy'))[5]
P = {}
for k in ['base', 'all', 'offset', 'stars', 'lgb', 'cat']:
    P[k] = np.mean([fit(k, s) for s in SEEDS], axis=0)
    log('%-7s trees %4d  test per-user %.4f pooled %.4f' % (k, trees[k], per_user(u_te, y_te, P[k]).mean(), roc_auc_score(y_te, P[k])))
rk = lambda a: pd.Series(a).rank(pct=True).values
P['ens'] = np.mean([rk(P[k]) for k in ('all', 'stars', 'lgb', 'cat')], axis=0)
P['ens_cat_all'] = np.mean([rk(P[k]) for k in ('all', 'cat')], axis=0)
res = dict(trees=trees, seeds=len(SEEDS), notebook=dict(per_user=float(per_user(u_te, y_te, v2x5).mean()), pooled=float(roc_auc_score(y_te, v2x5))), test={})
for k, p in P.items():
    res['test'][k] = dict(per_user=float(per_user(u_te, y_te, p).mean()), pooled=float(roc_auc_score(y_te, p)),
                          vs_notebook=compare(p, v2x5), vs_base_refit=compare(p, P['base']))
    r = res['test'][k]
    log('%-12s per-user %.4f (vs notebook %+.4f %s) pooled %.4f (%+.4f %s)' % (
        k, r['per_user'], r['vs_notebook']['per_user'], np.round(r['vs_notebook']['per_user_ci'], 4), r['pooled'],
        r['vs_notebook']['pooled'], np.round(r['vs_notebook']['pooled_ci'], 4)))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(WORK, 'peruser_final_test_preds.npy'), np.vstack([P[k] for k in P]))
json.dump(list(P), open(os.path.join(WORK, 'peruser_final_test_keys.json'), 'w'))
log('done')
