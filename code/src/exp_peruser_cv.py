# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Per-user ROC AUC, step 3: the methods of exp_peruser.py compared by 5-fold cross-validation over all training users
(about 3x the users of one validation split, so small differences are not chosen by chance), plus two new targets.
Each fold: train on 4/5 of the training users, choose the number of trees on 15% of those users, score the held-out
fifth. Every method sees the same folds; differences are paired per user, with a user-level bootstrap.
Methods: V2; V2 + each feature group; all groups; user offset; weights x3; star regression (1-5 stars) and residual
regression (stars minus the user's history mean) on all groups; XGBoost pairwise ranking; LightGBM; LightGBM
lambdarank; CatBoost with recipe and author IDs; an equal-weight average. The best few are then fit on every training
user (5 seeds) and scored once on the test users, against the notebook's XGBoost.
usage: python exp_peruser_cv.py"""
import ctypes, json, os, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBClassifier, XGBRanker, XGBRegressor
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT = os.path.join(ROOT, 'results', 'exp_peruser_cv.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
y_tr, y_te = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)
s_tr = train['rating'].values.astype(float)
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
GROUPS = {g: [c for c in F1.columns if c.startswith(g + '_')] for g in ['tx', 'asp', 'ut', 'ii', 'mf', 'em', 'ct']}
ALL = V2 + sum(GROUPS.values(), [])
UCOLS = [c for c in ALL if XTR.groupby(u_tr)[c].nunique(dropna=False).max() <= 1]
XP = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
          reg_lambda=30.0, reg_alpha=0.0, n_jobs=16)
LGB = dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
           reg_lambda=30.0, verbose=-1, n_jobs=16)
GRID = [10, 25, 50, 75, 100, 150, 200, 300, 400, 600]
SEED = [67]                                       # changed for the test seeds


def per_user(u, y, p):
    """ROC AUC of each user with both classes (Series indexed by user)"""
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


def pick(score_at, metric, u, y):
    vals = {n: (per_user(u, y, score_at(n)).mean() if metric == 'user' else roc_auc_score(y, score_at(n))) for n in GRID}
    return max(vals, key=vals.get)


def srt(u):
    return np.argsort(u, kind='stable')


def gsize(u):
    return pd.Series(u).groupby(u, sort=False).size().values


# each method: (A, B, inner) index arrays into the given X/y -> scores for B. A = rows to fit, inner = rows to pick trees
def m_xgb(cols, kind='clf', weight=None, offset=False):
    def run(X, A, I, B, target, u, Xb):
        tA, tI = target[A], target[I]
        mA = mI = mB = None
        if offset:
            Z = X[UCOLS].fillna(X[UCOLS].iloc[A].median())
            mu, sd = Z.iloc[A].mean(), Z.iloc[A].std() + 1e-9
            lr = LogisticRegression(C=1.0, max_iter=2000).fit((Z.iloc[A] - mu) / sd, y_all[A])
            Zb = Xb[UCOLS].fillna(X[UCOLS].iloc[A].median())
            mA, mI, mB = (lr.decision_function((z - mu) / sd) for z in (Z.iloc[A], Z.iloc[I], Zb))
        if kind == 'rank':
            o = srt(u[A])
            m = XGBRanker(objective='rank:pairwise', lambdarank_pair_method='mean', lambdarank_num_pair_per_sample=8,
                          n_estimators=max(GRID), random_state=SEED[0], **dict(XP, learning_rate=0.05))
            m.fit(X.iloc[A][cols].iloc[o], tA[o], qid=u[A][o])
            n = pick(lambda n: m.predict(X.iloc[I][cols], iteration_range=(0, n)), 'user', u[I], y_all[I])
            return m.predict(Xb[cols], iteration_range=(0, n)), n
        Model = XGBRegressor if kind == 'reg' else XGBClassifier
        m = Model(n_estimators=max(GRID), random_state=SEED[0], **XP)
        m.fit(X.iloc[A][cols], tA, sample_weight=None if weight is None else weight[A], base_margin=mA)
        f = (lambda Xs, mg, n: m.predict(Xs, iteration_range=(0, n), base_margin=mg)) if kind == 'reg' else \
            (lambda Xs, mg, n: m.predict(Xs, output_margin=True, iteration_range=(0, n), base_margin=mg))
        n = pick(lambda n: f(X.iloc[I][cols], mI, n), 'pooled', u[I], y_all[I])
        return f(Xb[cols], mB, n), n
    return run


def m_lgb(rank=False):
    def run(X, A, I, B, target, u, Xb):
        if rank:
            o = srt(u[A])
            m = lgb.LGBMRanker(objective='lambdarank', n_estimators=max(GRID), random_state=SEED[0], **LGB)
            m.fit(X.iloc[A][ALL].iloc[o], target[A][o], group=gsize(u[A][o]))
            n = pick(lambda n: m.predict(X.iloc[I][ALL], num_iteration=n), 'user', u[I], y_all[I])
        else:
            m = lgb.LGBMClassifier(n_estimators=max(GRID), random_state=SEED[0], **LGB).fit(X.iloc[A][ALL], target[A])
            n = pick(lambda n: m.predict_proba(X.iloc[I][ALL], num_iteration=n)[:, 1], 'pooled', u[I], y_all[I])
        return (m.predict(Xb[ALL], num_iteration=n) if rank else m.predict_proba(Xb[ALL], num_iteration=n)[:, 1]), n
    return run


CB = ALL + ['r_id', 'a_id']


def m_cat():
    def run(X, A, I, B, target, u, Xb):
        pool = lambda Xs, y=None: Pool(Xs[CB], y, cat_features=[len(ALL), len(ALL) + 1])
        m = CatBoostClassifier(iterations=1500, learning_rate=0.08, depth=6, l2_leaf_reg=10, eval_metric='AUC', od_type='Iter',
                               od_wait=100, random_seed=SEED[0], thread_count=16, verbose=False)
        m.fit(pool(X.iloc[A], target[A]), eval_set=pool(X.iloc[I], y_all[I]))
        return m.predict_proba(pool(Xb))[:, 1], m.get_best_iteration() + 1
    return run


both = pd.Series(y_tr).groupby(u_tr).transform(lambda s: 0 < s.sum() < len(s)).values.astype(bool)
METHODS = {'base': (m_xgb(V2), 'y'), **{'g_' + g: (m_xgb(V2 + c), 'y') for g, c in GROUPS.items()},
           'all': (m_xgb(ALL), 'y'), 'offset': (m_xgb(ALL, offset=True), 'y'),
           'weight3': (m_xgb(ALL, weight=np.where(both, 3.0, 1.0)), 'y'),
           'stars': (m_xgb(ALL, kind='reg'), 'stars'), 'resid': (m_xgb(ALL, kind='reg'), 'resid'),
           'xgb_rank': (m_xgb(ALL, kind='rank'), 'y'), 'lgb': (m_lgb(), 'y'), 'lgb_rank': (m_lgb(rank=True), 'y'),
           'cat': (m_cat(), 'y')}
TARGETS = {'y': y_tr, 'stars': s_tr, 'resid': s_tr - XTR['u_mean_rating'].values}
NAMES = {'base': 'V2 (notebook XGBoost)', 'g_tx': '+ recipe review text', 'g_asp': '+ complaint match', 'g_ut': "+ user's own reviews",
         'g_ii': '+ item-item CF', 'g_mf': '+ matrix factorization', 'g_em': '+ sentence embeddings', 'g_ct': '+ residual taste',
         'all': '+ every group', 'offset': 'every group, user offset', 'weight3': 'every group, both-class users x3',
         'stars': 'every group, predict stars', 'resid': 'every group, predict stars minus user mean',
         'xgb_rank': 'every group, XGBoost pairwise ranking', 'lgb': 'LightGBM, every group',
         'lgb_rank': 'LightGBM lambdarank, every group', 'cat': 'CatBoost + recipe and author IDs', 'ens': 'average of all, stars, LightGBM, CatBoost'}
y_all = y_tr

oof = {k: np.zeros(len(train)) for k in METHODS}
trees = {k: [] for k in METHODS}
folds = list(GroupKFold(5).split(XTR, y_tr, u_tr))
for f, (A_all, B) in enumerate(folds):
    a, i = next(GroupShuffleSplit(1, test_size=0.15, random_state=f).split(A_all, groups=u_tr[A_all]))
    A, I = A_all[a], A_all[i]
    for k, (fn, t) in METHODS.items():
        p, n = fn(XTR, A, I, B, TARGETS[t], u_tr, XTR.iloc[B])
        oof[k][B] = p
        trees[k].append(int(n))
    log('fold %d done; per-user AUC so far: %s' % (f, {k: round(per_user(u_tr[B], y_tr[B], oof[k][B]).mean(), 4) for k in ('base', 'all', 'stars', 'cat')}))
# equal-weight average of within-fold ranks
oof['ens'] = np.zeros(len(train))
for A_all, B in folds:
    oof['ens'][B] = np.mean([pd.Series(oof[k][B]).rank(pct=True).values for k in ('all', 'stars', 'lgb', 'cat')], axis=0)


def boot(pu_new, pu_old, n=2000, seed=0):
    d = (pu_new - pu_old).dropna().values
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


PU = {k: per_user(u_tr, y_tr, p) for k, p in oof.items()}
res = dict(n_users_both=int(len(PU['base'])), cv={})
for k in oof:
    diff, ci = boot(PU[k], PU['base'])
    res['cv'][k] = dict(name=NAMES[k], per_user=float(PU[k].mean()), pooled_fold_mean=float(np.mean([roc_auc_score(y_tr[B], oof[k][B]) for _, B in folds])),
                        vs_base=diff, vs_base_ci=ci, trees=trees.get(k))
    log('CV %-44s per-user %.4f (%+.4f, %s)  pooled %.4f' % (NAMES[k], PU[k].mean(), diff, np.round(ci, 4), res['cv'][k]['pooled_fold_mean']))
json.dump(res, open(OUT, 'w'), indent=1, default=float)

# test: every training user, trees picked on 15% of them, 5 seeds; against the notebook's V2 (5 seeds)
v2x5 = np.load(os.path.join(WORK, 'xgb_test_preds.npy'))[5]
assert abs(per_user(u_te, y_te, v2x5).mean() - 0.6597) < 0.001
A_all = np.arange(len(train))
a, i = next(GroupShuffleSplit(1, test_size=0.15, random_state=99).split(A_all, groups=u_tr))
cands = [k for k in sorted(res['cv'], key=lambda k: -res['cv'][k]['per_user']) if k not in ('ens', 'base')][:4]
log('test candidates (best by CV):', cands)
test_p = {}
for k in set(cands) | {'all', 'stars', 'lgb', 'cat', 'base'}:
    fn, t = METHODS[k]
    ps = []
    for s in (67, 1, 2, 3, 4):
        SEED[0] = s
        p, n = fn(XTR, A_all[a], A_all[i], None, TARGETS[t], u_tr, XTE)
        ps.append(pd.Series(p).rank(pct=True).values if k in ('xgb_rank', 'lgb_rank') else p)
    test_p[k] = np.mean(ps, axis=0)
SEED[0] = 67
test_p['ens'] = np.mean([pd.Series(test_p[k]).rank(pct=True).values for k in ('all', 'stars', 'lgb', 'cat')], axis=0)
pu_v2 = per_user(u_te, y_te, v2x5)
res['test'] = {}
users = np.unique(u_te)
pos = pd.Series(np.arange(len(u_te))).groupby(u_te).apply(np.array).reindex(users).values
for k, p in test_p.items():
    diff, ci = boot(per_user(u_te, y_te, p), pu_v2)
    rng = np.random.default_rng(0)
    bp = []
    for _ in range(1000):
        idx = np.concatenate(pos[rng.integers(0, len(users), len(users))])
        bp.append(roc_auc_score(y_te[idx], p[idx]) - roc_auc_score(y_te[idx], v2x5[idx]))
    res['test'][k] = dict(name=NAMES[k], per_user=float(per_user(u_te, y_te, p).mean()), pooled=float(roc_auc_score(y_te, p)),
                          vs_notebook=diff, vs_notebook_ci=ci, pooled_vs_notebook=float(roc_auc_score(y_te, p) - roc_auc_score(y_te, v2x5)),
                          pooled_vs_notebook_ci=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))])
    log('test %-44s per-user %.4f (%+.4f, %s)  pooled %.4f' % (NAMES[k], res['test'][k]['per_user'], diff, np.round(ci, 4), res['test'][k]['pooled']))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(WORK, 'peruser_cv_test_preds.npy'), np.vstack([test_p[k] for k in sorted(test_p)]))
json.dump(sorted(test_p), open(os.path.join(WORK, 'peruser_cv_test_keys.json'), 'w'))
log('done')
