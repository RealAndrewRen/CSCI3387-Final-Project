# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Learning using privileged information: the review a user wrote after the meal, distilled into the pre-meal model.
  teacher  a TF-IDF logistic regression of review text, trained only on the target-free pool's reviews (it never sees a
           training target), reads each training rating's own review: how positive the person sounded
  student  the same XGBoost as exp_risk.py's best (every feature group + content risk; also V2), trained on the soft
           label  lam * stars-label + (1 - lam) * teacher  (binary cross-entropy accepts labels in [0, 1])
  scoring  always against the real star labels, with pre-meal features only: 5-fold cross-validation over training
           users (lam chosen there), then one refit on every training user (5 seeds) scored on test
usage: python exp_distill.py"""
import ctypes, json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from xgboost import XGBRegressor
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT = os.path.join(ROOT, 'results', 'exp_distill.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
pool = ns['pop_ratings'].drop(index=train.index)
y_tr, y_te = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
res = {}

# ---------------------------------------------------------------- teacher
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['review'])
text = raw['review'].fillna('').astype(str).str.lower()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300000, sublinear_tf=True, dtype=np.float32)
Xp = vec.fit_transform(text.loc[pool.index].values)
teacher = LogisticRegression(C=4.0, solver='liblinear').fit(Xp, (pool['y'].values == 1).astype(int))
t_tr = teacher.predict_proba(vec.transform(text.loc[train.index].values))[:, 1]
del Xp
res['teacher'] = dict(auc_on_training_targets=float(roc_auc_score(y_tr, t_tr)), mean_teacher=float(t_tr.mean()), mean_label=float(y_tr.mean()),
                      likes_read_as_disliked=float((t_tr[y_tr == 1] < 0.5).mean()), dislikes_read_as_liked=float((t_tr[y_tr == 0] > 0.5).mean()),
                      teacher_by_stars={int(s): float(t_tr[train['rating'].values == s].mean()) for s in range(1, 6)})
log('teacher on training targets (never trained on them): ROC AUC %.3f; mean %.3f vs label %.3f; likes read as disliked %.1f%%, '
    'dislikes read as liked %.1f%%' % (res['teacher']['auc_on_training_targets'], t_tr.mean(), y_tr.mean(),
                                       100 * res['teacher']['likes_read_as_disliked'], 100 * res['teacher']['dislikes_read_as_liked']))
log('teacher reading by stars:', {k: round(v, 3) for k, v in res['teacher']['teacher_by_stars'].items()})

# ---------------------------------------------------------------- student features (as exp_risk.py)
m2_cols = [c for c in ns['X_train_df'].columns if c not in ('user', 'y')]
F0 = pd.read_parquet(os.path.join(WORK, 'xgb_features.parquet'))
F1 = pd.read_parquet(os.path.join(WORK, 'peruser_features.parquet'))
RF = pd.read_parquet(os.path.join(WORK, 'risk_features.parquet'))
split = lambda F, s: F[F['_split'] == s].drop(columns='_split').reset_index(drop=True)
XTR = pd.concat([ns['X_train_df'][m2_cols].reset_index(drop=True), split(F0, 'train'), split(F1, 'train'), split(RF, 'train')], axis=1)
XTE = pd.concat([ns['X_test_df'][m2_cols].reset_index(drop=True), split(F0, 'test'), split(F1, 'test'), split(RF, 'test')], axis=1)
roll = [c for c in F0.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
V2 = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop + \
     [c for c in F0.columns if c not in roll + clean_pop + ['_split']]
BEST = V2 + [c for c in F1.columns if c != '_split'] + ['risk_prior', 'risk_post', 'risk_post_minus_global']
XP = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7, colsample_bytree=0.5,
          reg_lambda=30.0, reg_alpha=0.0, n_jobs=16)
GRID = [10, 25, 50, 75, 100, 150, 200, 300, 400, 600]
LAMS = [1.0, 0.75, 0.5, 0.25, 0.0]
VARIANTS = {('best', l): BEST for l in LAMS}
VARIANTS.update({('v2', l): V2 for l in (1.0, 0.5)})
key = lambda k: '%s lam=%.2f' % k


def per_user(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


def run(cols, lam, A, I, Xb, seed=67, n=None):
    q = lam * y_tr + (1 - lam) * t_tr
    m = XGBRegressor(objective='binary:logistic', n_estimators=max(GRID) if n is None else n, random_state=seed, **XP)
    m.fit(XTR.iloc[A][cols], q[A])                 # same loss as the classifier, but accepts labels in [0, 1]
    if n is None:    # trees picked against the real labels
        n = max(GRID, key=lambda t: roc_auc_score(y_tr[I], m.predict(XTR.iloc[I][cols], output_margin=True, iteration_range=(0, t))))
    return m.predict(Xb[cols], output_margin=True, iteration_range=(0, n)), n


oof = {k: np.zeros(len(train)) for k in VARIANTS}
trees = {k: [] for k in VARIANTS}
folds = list(GroupKFold(5).split(XTR, y_tr, u_tr))
for f, (A_all, B) in enumerate(folds):
    a, i = next(GroupShuffleSplit(1, test_size=0.15, random_state=f).split(A_all, groups=u_tr[A_all]))
    for k, cols in VARIANTS.items():
        p, n = run(cols, k[1], A_all[a], A_all[i], XTR.iloc[B])
        oof[k][B], _ = p, trees[k].append(int(n))
    log('fold %d: %s' % (f, {key(k): round(per_user(u_tr[B], y_tr[B], oof[k][B]).mean(), 4) for k in VARIANTS}))


def boot(d, n=2000, seed=0):
    d = d.dropna().values
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


PU = {k: per_user(u_tr, y_tr, p) for k, p in oof.items()}
res['cv'] = dict(n_users_both=int(len(PU[('best', 1.0)])), variants={})
for k in VARIANTS:
    ref = ('best', 1.0) if k[0] == 'best' else ('v2', 1.0)
    d, ci = boot(PU[k] - PU[ref])
    res['cv']['variants'][key(k)] = dict(per_user=float(PU[k].mean()), vs_hard_labels=d, ci=ci, trees=trees[k],
                                         pooled=float(np.mean([roc_auc_score(y_tr[B], oof[k][B]) for _, B in folds])))
    log('CV %-15s per-user %.4f (vs hard labels %+.4f %s) pooled %.4f' % (key(k), PU[k].mean(), d, np.round(ci, 4), res['cv']['variants'][key(k)]['pooled']))
lam_best = max((l for l in LAMS), key=lambda l: PU[('best', l)].mean())
res['cv']['lam_chosen'] = lam_best
log('lam chosen by CV: %.2f' % lam_best)
json.dump(res, open(OUT, 'w'), indent=1, default=float)

# ---------------------------------------------------------------- test, once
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
for k in [('best', 1.0), ('best', lam_best)] + ([] if lam_best == 1.0 else []):
    if k in TP:
        continue
    n = int(np.median(trees[k]))
    TP[k] = np.mean([run(VARIANTS[k], k[1], ALLROWS, None, XTE, seed=s, n=n)[0] for s in (67, 1, 2, 3, 4)], axis=0)
    log('test %-15s per-user %.4f pooled %.4f (%d trees)' % (key(k), per_user(u_te, y_te, TP[k]).mean(), roc_auc_score(y_te, TP[k]), n))
res['test'] = {key(k): dict(per_user=float(per_user(u_te, y_te, p).mean()), pooled=float(roc_auc_score(y_te, p)), vs_notebook=compare(p, v2x5))
               for k, p in TP.items()}
if lam_best != 1.0:
    res['test']['distilled_vs_hard'] = compare(TP[('best', lam_best)], TP[('best', 1.0)])
for k, v in res['test'].items():
    c = v.get('vs_notebook', v)
    log('test %-22s %s per-user %+.4f %s pooled %+.4f %s' % (k, 'vs notebook' if 'vs_notebook' in v else '', c['per_user'],
        np.round(c['per_user_ci'], 4), c['pooled'], np.round(c['pooled_ci'], 4)))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
