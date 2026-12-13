# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A new method for per-user ROC AUC: a recipe's risk of disappointing, learned from its content, used as the prior for
its observed dislike rate. Most test ratings are of recipes that few other users rated (37% have fewer than 5), and
those are disliked most often, yet every current feature shrinks their rate toward one global average.
  1. content model: logistic regression, trained on other users' ratings (exp_xgb.py's target-free pool, one weighted
     row per recipe and outcome), on the recipe's own step text, ingredients, tags and numbers. Out-of-fold over
     recipes, so a recipe's prior never uses its own ratings.
  2. empirical Bayes: posterior dislike rate = (dislikes + m * prior) / (ratings + m), m chosen on a random half of the
     pool ratings (likelihood of the other half), not on any target.
  3. evaluation as exp_peruser_cv.py: 5-fold cross-validation over training users (paired per-user differences, user
     bootstrap), then a refit on every training user (5 seeds) scored once on test.
usage: python exp_risk.py"""
import ast, ctypes, json, os, re, time, warnings
import numpy as np, pandas as pd
from scipy import sparse
from catboost import CatBoostClassifier, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT, FEAT = os.path.join(ROOT, 'results', 'exp_risk.json'), os.path.join(WORK, 'risk_features.parquet')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
n_rec = ns['n_recipes']
pool = ns['pop_ratings'].drop(index=train.index)
pr, pd_ = pool['r'].values, (pool['y'].values == -1).astype(float)
n_r = np.bincount(pr, minlength=n_rec).astype(float)
d_r = np.bincount(pr, pd_, minlength=n_rec)
g_rate = pd_.mean()
res = {}

# ---------------------------------------------------------------- 1. content model of a recipe's dislike rate
if os.path.exists(FEAT):
    RF = pd.read_parquet(FEAT)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    log('risk features loaded from cache')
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
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32)
    Xs = vec.fit_transform(steps.values)
    Xd = sparse.csr_matrix(StandardScaler().fit_transform(dense.fillna(dense.median()).values).astype(np.float32))
    X = sparse.hstack([Xs, sparse.csr_matrix(ns['ingredients_tfidf']), sparse.csr_matrix(ns['tags_tfidf']), Xd]).tocsr()
    log('recipe content matrix %s (steps %d, ingredients %d, tags %d, dense %d)' % (
        X.shape, Xs.shape[1], ns['ingredients_tfidf'].shape[1], ns['tags_tfidf'].shape[1], Xd.shape[1]))

    rated = np.where(n_r > 0)[0]

    def fit(idx, C):
        """binomial logistic regression: one row per recipe and outcome, weighted by the number of such ratings"""
        Xi = X[np.r_[idx, idx]]
        y = np.r_[np.ones(len(idx)), np.zeros(len(idx))]
        w = np.r_[d_r[idx], n_r[idx] - d_r[idx]]
        keep = w > 0
        return LogisticRegression(C=C, solver='liblinear', max_iter=300).fit(Xi[keep], y[keep], sample_weight=w[keep])

    def rating_auc(idx, p):
        """ROC AUC over the held-out recipes' pool ratings (each rating gets its recipe's prediction)"""
        y = np.r_[np.ones(len(idx)), np.zeros(len(idx))]
        w = np.r_[d_r[idx], n_r[idx] - d_r[idx]]
        return roc_auc_score(y, np.r_[p, p], sample_weight=w)

    a, b = next(KFold(5, shuffle=True, random_state=0).split(rated))
    cs = {}
    for C in (0.03, 0.1, 0.3, 1.0):
        cs[C] = rating_auc(rated[b], fit(rated[a], C).predict_proba(X[rated[b]])[:, 1])
        log('  content model C=%.2f: held-out recipes, rating-level ROC AUC %.4f' % (C, cs[C]))
    C = max(cs, key=cs.get)
    prior = np.zeros(n_rec)
    for a, b in KFold(5, shuffle=True, random_state=1).split(rated):
        prior[rated[b]] = fit(rated[a], C).predict_proba(X[rated[b]])[:, 1]
    unrated = np.where(n_r == 0)[0]
    full = fit(rated, C)
    prior[unrated] = full.predict_proba(X[unrated])[:, 1]
    oof_auc = rating_auc(rated, prior[rated])
    log('content prior: out-of-fold rating-level ROC AUC %.4f (C=%.2f)' % (oof_auc, C))

    # 2. empirical Bayes strength m, chosen on a random half of the pool ratings
    rng = np.random.default_rng(0)
    half = rng.random(len(pr)) < 0.5
    nA, dA = (np.bincount(pr[half], w, minlength=n_rec) for w in (None, pd_[half]))
    nB, dB = (np.bincount(pr[~half], w, minlength=n_rec) for w in (None, pd_[~half]))

    def heldout_ll(m, pri):
        q = np.clip((dA + m * pri) / (nA + m), 1e-4, 1 - 1e-4)
        return float((dB * np.log(q) + (nB - dB) * np.log(1 - q)).sum() / nB.sum())
    grid = [1, 2, 5, 10, 20, 50, 100, 200]
    ll_c = {m: heldout_ll(m, prior) for m in grid}
    ll_g = {m: heldout_ll(m, np.full(n_rec, g_rate)) for m in grid}
    m_c, m_g = max(ll_c, key=ll_c.get), max(ll_g, key=ll_g.get)
    log('held-out log-likelihood per rating: content prior %.5f (m=%d), global prior %.5f (m=%d)' % (ll_c[m_c], m_c, ll_g[m_g], m_g))
    post = (d_r + m_c * prior) / (n_r + m_c)
    post_g = (d_r + m_g * g_rate) / (n_r + m_g)
    res['content_model'] = dict(C=C, C_grid=cs, oof_rating_auc=oof_auc, m_content=m_c, m_global=m_g, ll_content=ll_c, ll_global=ll_g,
                                n_rated_recipes=int(len(rated)), top_risk_terms=None)
    coef = full.coef_.ravel()[:Xs.shape[1]]
    terms = np.array(vec.get_feature_names_out())
    res['content_model']['top_risk_terms'] = terms[np.argsort(-coef)[:25]].tolist()
    res['content_model']['top_safe_terms'] = terms[np.argsort(coef)[:25]].tolist()
    log('step words that raise risk:', res['content_model']['top_risk_terms'][:15])
    log('step words that lower risk:', res['content_model']['top_safe_terms'][:15])
    rows = pd.concat([train, test])
    r = rows['r'].values
    RF = pd.DataFrame({'risk_prior': prior[r], 'risk_post': post[r], 'risk_post_global': post_g[r],
                       'risk_post_minus_global': post[r] - post_g[r]}).astype(np.float32)
    RF['_split'] = np.r_[np.repeat('train', len(train)), np.repeat('test', len(test))]
    RF.to_parquet(FEAT)
    json.dump(res, open(OUT, 'w'), indent=1, default=float)

# diagnostic on test rows: does the content prior order dislikes of rarely rated recipes?
te_r = test['r'].values
y_te = (test['y'].values == 1).astype(int)
RFte = RF[RF['_split'] == 'test'].reset_index(drop=True)
diag = {}
for lo, hi, name in [(0, 0, '0'), (1, 4, '1-4'), (5, 19, '5-19'), (20, 10 ** 9, '20+')]:
    m = (n_r[te_r] >= lo) & (n_r[te_r] <= hi)
    diag[name] = dict(rows=int(m.sum()), auc_content_post=float(roc_auc_score(y_te[m], -RFte['risk_post'].values[m])),
                      auc_global_post=float(roc_auc_score(y_te[m], -RFte['risk_post_global'].values[m])) if lo > 0 else 0.5)
    log('test rows, recipes with %s pool ratings (%d rows): ROC AUC content posterior %.3f, global posterior %.3f' % (
        name, m.sum(), diag[name]['auc_content_post'], diag[name]['auc_global_post']))
res['test_rows_by_pool_count'] = diag

# ---------------------------------------------------------------- 3. per-user ROC AUC, as exp_peruser_cv.py
y_tr = (train['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
m2_cols = [c for c in ns['X_train_df'].columns if c not in ('user', 'y')]
F0 = pd.read_parquet(os.path.join(WORK, 'xgb_features.parquet'))
F1 = pd.read_parquet(os.path.join(WORK, 'peruser_features.parquet'))
split = lambda F, s: F[F['_split'] == s].drop(columns='_split').reset_index(drop=True)
XTR = pd.concat([ns['X_train_df'][m2_cols].reset_index(drop=True), split(F0, 'train'), split(F1, 'train'), split(RF, 'train')], axis=1)
XTE = pd.concat([ns['X_test_df'][m2_cols].reset_index(drop=True), split(F0, 'test'), split(F1, 'test'), split(RF, 'test')], axis=1)
auth = pd.factorize(ns['contributor'])[0]
for Xx, d in ((XTR, train), (XTE, test)):
    Xx['r_id'], Xx['a_id'] = d['r'].values.astype(str), auth[d['r'].values].astype(str)
roll = [c for c in F0.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
V2 = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop + \
     [c for c in F0.columns if c not in roll + clean_pop + ['_split']]
ALL = V2 + [c for c in F1.columns if c != '_split']
RISK = ['risk_prior', 'risk_post', 'risk_post_minus_global']
SETS = {'base': V2, 'base_risk': V2 + RISK, 'all': ALL, 'all_risk': ALL + RISK, 'cat': ALL, 'cat_risk': ALL + RISK}
NAMES = {'base': 'V2 (notebook XGBoost)', 'base_risk': 'V2 + content risk', 'all': 'every group', 'all_risk': 'every group + content risk',
         'cat': 'CatBoost, every group', 'cat_risk': 'CatBoost, every group + content risk'}
XP = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
          reg_lambda=30.0, reg_alpha=0.0, n_jobs=16)
GRID = [10, 25, 50, 75, 100, 150, 200, 300, 400, 600]


def per_user(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


def run(k, A, I, Xb, seed=67, n=None):
    """fit on rows A; trees picked on rows I by pooled ROC AUC unless n is given; scores for Xb"""
    cols = SETS[k]
    if k.startswith('cat'):
        CB = cols + ['r_id', 'a_id']
        pool_ = lambda Xs, y=None: Pool(Xs[CB], y, cat_features=[len(cols), len(cols) + 1])
        kw = dict(learning_rate=0.08, depth=6, l2_leaf_reg=10, random_seed=seed, thread_count=16, verbose=False)
        if n is None:
            m = CatBoostClassifier(iterations=1500, eval_metric='AUC', od_type='Iter', od_wait=100, **kw)
            m.fit(pool_(XTR.iloc[A], y_tr[A]), eval_set=pool_(XTR.iloc[I], y_tr[I]))
            return m.predict_proba(pool_(Xb))[:, 1], m.get_best_iteration() + 1
        m = CatBoostClassifier(iterations=n, **kw).fit(pool_(XTR.iloc[A], y_tr[A]))
        return m.predict_proba(pool_(Xb))[:, 1], n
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
PAIRS = [('base_risk', 'base'), ('all_risk', 'all'), ('cat_risk', 'cat'), ('all', 'base'), ('all_risk', 'base'), ('cat_risk', 'base')]
res['cv'] = dict(n_users_both=int(len(PU['base'])), per_user={k: float(v.mean()) for k, v in PU.items()}, trees=trees,
                 pooled={k: float(np.mean([roc_auc_score(y_tr[B], oof[k][B]) for _, B in folds])) for k in SETS}, diffs={})
for a_, b_ in PAIRS:
    d, ci = boot(PU[a_] - PU[b_])
    res['cv']['diffs']['%s - %s' % (a_, b_)] = dict(diff=d, ci=ci)
    log('CV %-36s - %-24s per-user %+.4f %s' % (NAMES[a_], NAMES[b_], d, np.round(ci, 4)))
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
    log('test %-36s per-user %.4f pooled %.4f (%d trees)' % (NAMES[k], per_user(u_te, y_te, TP[k]).mean(), roc_auc_score(y_te, TP[k]), n))
res['test'] = dict(per_user={k: float(per_user(u_te, y_te, p).mean()) for k, p in TP.items()},
                   pooled={k: float(roc_auc_score(y_te, p)) for k, p in TP.items()}, notebook_per_user=float(per_user(u_te, y_te, v2x5).mean()), diffs={})
for a_, b_ in [('base_risk', 'base'), ('all_risk', 'all'), ('cat_risk', 'cat')]:
    res['test']['diffs']['%s - %s' % (a_, b_)] = compare(TP[a_], TP[b_])
for a_ in ('all_risk', 'cat_risk'):
    res['test']['diffs']['%s - notebook' % a_] = compare(TP[a_], v2x5)
for k, v in res['test']['diffs'].items():
    log('test %-28s per-user %+.4f %s  pooled %+.4f %s' % (k, v['per_user'], np.round(v['per_user_ci'], 4), v['pooled'], np.round(v['pooled_ci'], 4)))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(WORK, 'risk_test_preds.npy'), np.vstack([TP[k] for k in SETS]))
log('done')
