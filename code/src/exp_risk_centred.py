# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Per-user ROC AUC: a generosity-corrected version of exp_risk.py's empirical-Bayes recipe score.
Per-user ROC AUC compares recipes within one user, so how generous the *other* raters of a recipe were is noise. Here
each pool rating is first centred on its rater's own (shrunk) mean, and the recipe's mean centred rating is shrunk toward
a content prior (ridge regression on the same step text, ingredients, tags and numbers as exp_risk.py, out-of-fold over
recipes, trained on the target-free pool). The penalty and the shrinkage strength are chosen on the pool only (held-out
recipes, then a random half-split of the ratings), never on a target.
Evaluation as exp_risk.py: 5-fold CV over training users (paired per-user differences, user bootstrap), then a refit on
every training user (5 seeds) scored once on test, compared with exp_risk.py's best model and the notebook's.
usage: python exp_risk_centred.py"""
import ast, ctypes, json, os, time, warnings
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT, FEAT = os.path.join(ROOT, 'results', 'exp_risk_centred.json'), os.path.join(WORK, 'risk_centred_features.parquet')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
n_rec = ns['n_recipes']
pool = ns['pop_ratings'].drop(index=train.index)
assert not pool.index.isin(test.index).any()
pr = pool['r'].values
ps = pool['rating'].values.astype(float)
pu = pd.factorize(pool['user_id'])[0]
umean = (np.bincount(pu, ps) + 5 * ps.mean()) / (np.bincount(pu) + 5)      # rater's mean, shrunk toward the global mean
pc = ps - umean[pu]                                                       # centred pool rating
n_r = np.bincount(pr, minlength=n_rec).astype(float)
s_r = np.bincount(pr, pc, minlength=n_rec)
res = {}

# ---------------------------------------------------------------- 1. content prior of the centred rating, then EB
if os.path.exists(FEAT):
    CF = pd.read_parquet(FEAT)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    log('centred features loaded from cache')
else:
    raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'steps', 'description', 'submitted']).set_index('id')
    raw = raw.loc[ns['recipes']['id'].values].reset_index()
    steps = raw['steps'].fillna('[]').map(lambda s: ' . '.join(ast.literal_eval(s)) if s.startswith('[') else s).str.lower()
    desc = raw['description'].fillna('').str.lower()
    rec = ns['recipes']
    CUES = {'vague': r"to taste|as needed|a pinch|a dash|handful|a can\b|1 can\b|a package|1 package|a jar\b",
            'precise': r"candy thermometer|soft ball|hard ball|hard crack|thermometer|temper\b|meringue|souffle|custard|caramel",
            'dough': r"\byeast\b|\bknead|\brise\b|punch down|proof",
            'until': r"\buntil\b", 'overnight': r"overnight|refrigerate|chill|freeze|marinate",
            'bake': r"\bbake|\boven\b|preheat", 'microwave': r"microwave", 'crockpot': r"crock ?pot|slow cooker"}
    dense = pd.DataFrame({'log_minutes': np.log1p(rec['minutes'].clip(0, 10 ** 5).values), 'n_steps': rec['n_steps'].values,
                          'n_ingredients': rec['n_ingredients'].values, 'log_step_words': np.log1p(steps.str.split().str.len().values),
                          'log_desc_words': np.log1p(desc.str.split().str.len().fillna(0).values),
                          'year': pd.to_datetime(raw['submitted']).dt.year.values})
    for c, p in CUES.items():
        dense['cue_' + c] = np.log1p(steps.str.count(p).values)
    nut = np.log1p(np.clip(np.asarray(ns['nutrition'], dtype=float), 0, None))
    for j in range(nut.shape[1]):
        dense['nut_%d' % j] = nut[:, j]
    Xs = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32).fit_transform(steps.values)
    Xd = sparse.csr_matrix(StandardScaler().fit_transform(dense.fillna(dense.median()).values).astype(np.float32))
    X = sparse.hstack([Xs, sparse.csr_matrix(ns['ingredients_tfidf']), sparse.csr_matrix(ns['tags_tfidf']), Xd]).tocsr()
    rated = np.where(n_r > 0)[0]
    ybar = s_r[rated] / n_r[rated]
    log('content matrix %s, %d rated recipes' % (X.shape, len(rated)))
    fit = lambda idx, al: Ridge(alpha=al, solver='sparse_cg', max_iter=300).fit(X[rated[idx]], ybar[idx], sample_weight=n_r[rated[idx]])

    a, b = next(KFold(5, shuffle=True, random_state=0).split(rated))
    grid = {}
    for al in (30.0, 100.0, 300.0, 1000.0):
        p = fit(a, al).predict(X[rated[b]])
        grid[al] = float(np.average((ybar[b] - p) ** 2, weights=n_r[rated[b]]))
        log('  ridge alpha=%g: held-out recipes, rating-weighted MSE %.5f' % (al, grid[al]))
    al = min(grid, key=grid.get)
    prior = np.zeros(n_rec)
    for a, b in KFold(5, shuffle=True, random_state=1).split(rated):
        prior[rated[b]] = fit(a, al).predict(X[rated[b]])
    unr = np.where(n_r == 0)[0]
    prior[unr] = Ridge(alpha=al, solver='sparse_cg', max_iter=300).fit(X[rated], ybar, sample_weight=n_r[rated]).predict(X[unr])
    log('content prior done (alpha=%g); out-of-fold rating-weighted MSE %.5f, zero prior %.5f' % (
        al, np.average((ybar - prior[rated]) ** 2, weights=n_r[rated]), np.average(ybar ** 2, weights=n_r[rated])))

    # 2. shrinkage strength m: predict one random half of the pool ratings from the other half
    rng = np.random.default_rng(0)
    half = rng.random(len(pr)) < 0.5
    nA, sA = np.bincount(pr[half], minlength=n_rec), np.bincount(pr[half], pc[half], minlength=n_rec)
    nB, sB = np.bincount(pr[~half], minlength=n_rec), np.bincount(pr[~half], pc[~half], minlength=n_rec)

    def heldout_mse(m, pri):
        q = (sA + m * pri) / (nA + m)
        return float((nB * q ** 2 - 2 * q * sB).sum() / nB.sum())        # + a constant (the B ratings' own squares)
    mgrid = [1, 2, 5, 10, 20, 50, 100]
    mse_c = {m: heldout_mse(m, prior) for m in mgrid}
    mse_g = {m: heldout_mse(m, np.zeros(n_rec)) for m in mgrid}
    m_c, m_g = min(mse_c, key=mse_c.get), min(mse_g, key=mse_g.get)
    log('held-out half: content prior m=%d (%.5f), zero prior m=%d (%.5f)' % (m_c, mse_c[m_c], m_g, mse_g[m_g]))
    post = (s_r + m_c * prior) / (n_r + m_c)
    post_g = s_r / (n_r + m_g)
    rows = pd.concat([train, test])
    r = rows['r'].values
    CF = pd.DataFrame({'cen_prior': prior[r], 'cen_post': post[r], 'cen_post_global': post_g[r],
                       'cen_post_minus_global': post[r] - post_g[r]}).astype(np.float32)
    CF['_split'] = np.r_[np.repeat('train', len(train)), np.repeat('test', len(test))]
    CF.to_parquet(FEAT)
    res['content_model'] = dict(alpha=al, alpha_grid=grid, m_content=m_c, m_global=m_g, mse_content=mse_c, mse_global=mse_g)
    json.dump(res, open(OUT, 'w'), indent=1, default=float)

# ---------------------------------------------------------------- 3. per-user ROC AUC, as exp_risk.py
y_tr = (train['y'].values == 1).astype(int)
y_te = (test['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
m2_cols = [c for c in ns['X_train_df'].columns if c not in ('user', 'y')]
F0 = pd.read_parquet(os.path.join(WORK, 'xgb_features.parquet'))
F1 = pd.read_parquet(os.path.join(WORK, 'peruser_features.parquet'))
RF = pd.read_parquet(os.path.join(WORK, 'risk_features.parquet'))
split = lambda F, s: F[F['_split'] == s].drop(columns='_split').reset_index(drop=True)
XTR = pd.concat([ns['X_train_df'][m2_cols].reset_index(drop=True), split(F0, 'train'), split(F1, 'train'), split(RF, 'train'), split(CF, 'train')], axis=1)
XTE = pd.concat([ns['X_test_df'][m2_cols].reset_index(drop=True), split(F0, 'test'), split(F1, 'test'), split(RF, 'test'), split(CF, 'test')], axis=1)
roll = [c for c in F0.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
V2 = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop + \
     [c for c in F0.columns if c not in roll + clean_pop + ['_split']]
ALL = V2 + [c for c in F1.columns if c != '_split']
RISK = ['risk_prior', 'risk_post', 'risk_post_minus_global']
CEN = ['cen_prior', 'cen_post', 'cen_post_minus_global']
SETS = {'base_risk': V2 + RISK, 'base_risk_cen': V2 + RISK + CEN, 'all_risk': ALL + RISK, 'all_risk_cen': ALL + RISK + CEN}
NAMES = {'base_risk': 'V2 + content risk', 'base_risk_cen': 'V2 + content risk + centred',
         'all_risk': 'every group + content risk', 'all_risk_cen': 'every group + content risk + centred'}
XP = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
          reg_lambda=30.0, reg_alpha=0.0, n_jobs=16)
GRID = [10, 25, 50, 75, 100, 150, 200, 300, 400, 600]


def per_user(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


# single-feature check on training users (as the scratch diagnostic)
res['single_feature_train'] = {c: float(per_user(u_tr, y_tr, s * XTR[c].values).mean()) for c, s in
                               [('risk_post', -1), ('cen_post', 1), ('cen_prior', 1), ('risk_prior', -1)]}
log('single-feature per-user ROC AUC, training users:', {k: round(v, 4) for k, v in res['single_feature_train'].items()})


def run(k, A, I, Xb, seed=67, n=None):
    cols = SETS[k]
    m = XGBClassifier(n_estimators=max(GRID) if n is None else n, random_state=seed, **XP).fit(XTR.iloc[A][cols], y_tr[A])
    if n is None:
        n = max(GRID, key=lambda t: roc_auc_score(y_tr[I], m.predict(XTR.iloc[I][cols], output_margin=True, iteration_range=(0, t))))
    return m.predict(Xb[cols], output_margin=True, iteration_range=(0, n)), n


oof = {k: np.zeros(len(train)) for k in SETS}
trees = {k: [] for k in SETS}
folds = list(GroupKFold(5).split(XTR, y_tr, u_tr))
for f, (A_all, B) in enumerate(folds):
    a, i = next(GroupShuffleSplit(1, test_size=0.15, random_state=f).split(A_all, groups=u_tr[A_all]))
    for k in SETS:
        p, n = run(k, A_all[a], A_all[i], XTR.iloc[B])
        oof[k][B] = p
        trees[k].append(int(n))
    log('fold %d: %s' % (f, {k: round(per_user(u_tr[B], y_tr[B], oof[k][B]).mean(), 4) for k in SETS}))


def boot(dif, n=2000, seed=0):
    d = dif.dropna().values
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


PU = {k: per_user(u_tr, y_tr, p) for k, p in oof.items()}
res['cv'] = dict(n_users_both=int(len(PU['all_risk'])), per_user={k: float(v.mean()) for k, v in PU.items()}, trees=trees,
                 pooled={k: float(np.mean([roc_auc_score(y_tr[B], oof[k][B]) for _, B in folds])) for k in SETS}, diffs={})
for a_, b_ in [('base_risk_cen', 'base_risk'), ('all_risk_cen', 'all_risk')]:
    d, ci = boot(PU[a_] - PU[b_])
    res['cv']['diffs']['%s - %s' % (a_, b_)] = dict(diff=d, ci=ci)
    log('CV %-40s - %-28s per-user %+.4f %s' % (NAMES[a_], NAMES[b_], d, np.round(ci, 4)))
json.dump(res, open(OUT, 'w'), indent=1, default=float)

# test: every training user, median CV tree count, 5 seeds
v2x5 = np.load(os.path.join(WORK, 'xgb_test_preds.npy'))[5]
users = np.unique(u_te)
pos = pd.Series(np.arange(len(u_te))).groupby(u_te).apply(np.array).reindex(users).values


def compare(p, q, n=1000, seed=0):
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


ALLROWS = np.arange(len(train))
TP = {}
for k in SETS:
    n = int(np.median(trees[k]))
    TP[k] = np.mean([run(k, ALLROWS, None, XTE, seed=s, n=n)[0] for s in (67, 1, 2, 3, 4)], axis=0)
    log('test %-40s per-user %.4f pooled %.4f (%d trees)' % (NAMES[k], per_user(u_te, y_te, TP[k]).mean(), roc_auc_score(y_te, TP[k]), n))
res['test'] = dict(per_user={k: float(per_user(u_te, y_te, p).mean()) for k, p in TP.items()},
                   pooled={k: float(roc_auc_score(y_te, p)) for k, p in TP.items()}, notebook_per_user=float(per_user(u_te, y_te, v2x5).mean()), diffs={})
for a_, b_ in [('base_risk_cen', 'base_risk'), ('all_risk_cen', 'all_risk')]:
    res['test']['diffs']['%s - %s' % (a_, b_)] = compare(TP[a_], TP[b_])
res['test']['diffs']['all_risk_cen - notebook'] = compare(TP['all_risk_cen'], v2x5)
for k, v in res['test']['diffs'].items():
    log('test %-30s per-user %+.4f %s  pooled %+.4f %s' % (k, v['per_user'], np.round(v['per_user_ci'], 4), v['pooled'], np.round(v['pooled_ci'], 4)))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(WORK, 'risk_centred_test_preds.npy'), np.vstack([TP[k] for k in SETS]))
log('done')
