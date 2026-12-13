# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""How much better can the content risk prior of exp_risk.py get? Recipe level only (no user model): out-of-fold over
recipes (same folds as exp_risk.py), scored as ROC AUC over the held-out recipes' pool ratings, overall and for recipes
with few ratings (as a recipe's first ratings arrive, held out by a half-split of each recipe's ratings).
  L   exp_risk.py's logistic regression on step text, ingredients, tags and numbers
  E   LightGBM on sentence embeddings (name, description, ingredients) and the same numbers
  LE  average of L and E
  +A  the author's other recipes: their dislike rate, shrunk toward the content prior (a two-level prior)
usage: python exp_risk_headroom.py"""
import ast, json, os, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
WORK = os.path.join(ROOT, 'results', 'dev_work')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
ns = load_env()
n_rec = ns['n_recipes']
pool = ns['pop_ratings'].drop(index=ns['train'].index)
pr, pdis = pool['r'].values, (pool['y'].values == -1).astype(float)
n_r = np.bincount(pr, minlength=n_rec).astype(float)
d_r = np.bincount(pr, pdis, minlength=n_rec)
rated = np.where(n_r > 0)[0]
auth = pd.factorize(ns['contributor'])[0]

raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'steps', 'description', 'submitted']).set_index('id')
raw = raw.loc[ns['recipes']['id'].values].reset_index()
steps = raw['steps'].fillna('[]').map(lambda s: ' . '.join(ast.literal_eval(s)) if s.startswith('[') else s).str.lower()
rec = ns['recipes']
dense = pd.DataFrame({'log_minutes': np.log1p(rec['minutes'].clip(0, 10 ** 5).values), 'n_steps': rec['n_steps'].values,
                      'n_ingredients': rec['n_ingredients'].values, 'log_step_words': np.log1p(steps.str.split().str.len().values),
                      'year': pd.to_datetime(raw['submitted']).dt.year.values})
nut = np.log1p(np.clip(np.asarray(ns['nutrition'], dtype=float), 0, None))
for j in range(nut.shape[1]):
    dense['nut_%d' % j] = nut[:, j]
Xs = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32).fit_transform(steps.values)
Xd = StandardScaler().fit_transform(dense.fillna(dense.median()).values).astype(np.float32)
XL = sparse.hstack([Xs, sparse.csr_matrix(ns['ingredients_tfidf']), sparse.csr_matrix(ns['tags_tfidf']), sparse.csr_matrix(Xd)]).tocsr()
E = np.load(os.path.join(WORK, 'recipe_minilm.npy')).astype(np.float32)
XE = np.hstack([E, Xd, np.asarray(ns['tags_01'].sum(axis=1)).reshape(-1, 1)])
log('features ready')


def auc(idx, p, nn=n_r, dd=d_r):
    y = np.r_[np.ones(len(idx)), np.zeros(len(idx))]
    w = np.r_[dd[idx], nn[idx] - dd[idx]]
    return roc_auc_score(y, np.r_[p, p], sample_weight=w)


folds = list(KFold(5, shuffle=True, random_state=1).split(rated))
P = {k: np.zeros(n_rec) for k in ('L', 'E')}
for a, b in folds:
    A, B = rated[a], rated[b]
    Xi, y = XL[np.r_[A, A]], np.r_[np.ones(len(A)), np.zeros(len(A))]
    w = np.r_[d_r[A], n_r[A] - d_r[A]]
    k = w > 0
    P['L'][B] = LogisticRegression(C=0.03, solver='liblinear', max_iter=300).fit(Xi[k], y[k], sample_weight=w[k]).predict_proba(XL[B])[:, 1]
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.5, reg_lambda=10, verbose=-1, n_jobs=16)
    XEi = XE[np.r_[A, A]]
    m.fit(XEi[k], y[k], sample_weight=w[k])
    P['E'][B] = m.predict_proba(XE[B])[:, 1]
    log('fold done')
rk = lambda x: pd.Series(x).rank(pct=True).values
P['LE'] = np.zeros(n_rec)
P['LE'][rated] = (rk(P['L'][rated]) + rk(P['E'][rated])) / 2 * P['L'][rated].mean() * 2   # rank average, rescaled near the mean
P['LE'][rated] = (P['L'][rated] + P['E'][rated]) / 2

# two-level prior: the author's OTHER recipes (leave this recipe out), shrunk toward the content prior
a_n = np.bincount(auth, n_r, minlength=auth.max() + 1)
a_d = np.bincount(auth, d_r, minlength=auth.max() + 1)
res = {'overall': {}, 'young': {}}
for name in ('L', 'E', 'LE'):
    res['overall'][name] = auc(rated, P[name][rated])
for base in ('L', 'LE'):
    a_p = np.bincount(auth, P[base] * n_r, minlength=auth.max() + 1)
    on, od, op = a_n[auth] - n_r, a_d[auth] - d_r, a_p[auth] - P[base] * n_r     # other recipes of the same author
    for ma in (5, 20, 50):
        # the author's excess over what the content model expects for their other recipes, shrunk
        excess = (od - op) / (on + ma)
        P['%s+A%d' % (base, ma)] = np.clip(P[base] + excess, 1e-4, 0.99)
        res['overall']['%s+A%d' % (base, ma)] = auc(rated, P['%s+A%d' % (base, ma)][rated])

# recipes with few ratings: split each recipe's pool ratings in half; prior + first half (up to 4 ratings) predicts the rest
rng = np.random.default_rng(0)
half = rng.random(len(pr)) < 0.5
nA, dA = (np.bincount(pr[half], w, minlength=n_rec) for w in (None, pdis[half]))
nB, dB = (np.bincount(pr[~half], w, minlength=n_rec) for w in (None, pdis[~half]))
young = rated[(nA[rated] <= 4) & (nB[rated] > 0)]
for name, p in P.items():
    post = (dA + 20 * p) / (nA + 20)
    res['young'][name] = auc(young, post[young], nB, dB)
res['young']['global'] = auc(young, ((dA + 20 * pdis.mean()) / (nA + 20))[young], nB, dB)
log(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(ROOT, 'results', 'exp_risk_headroom.json'), 'w'), indent=1)
