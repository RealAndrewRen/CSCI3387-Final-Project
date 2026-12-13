# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Per-user ROC AUC, step 2: which methods rank one person's recipes better? Same rows, split, validation users and
settings as the improved XGBoost (exp_xgb.py, V2). Every choice is made on validation per-user ROC AUC; test users are
scored for every variant but decide nothing.
  feature groups (exp_peruser_feats.py), each added alone to V2, then together
  training: a user offset (a user-only logistic model as base margin, so the trees model differences within a user),
            weights that favour users with both likes and dislikes, a pairwise ranking objective within users,
            classifier + ranker, no user-constant features, the every-rating model with its running statistics frozen
  learners: LightGBM (binary and lambdarank), CatBoost with recipe and author IDs as categories, and their average
  final:    the best on validation, 5 seeds, against the notebook's XGBoost (V2, 5 seeds) with a user-level bootstrap
usage: python exp_peruser.py"""
import ctypes, json, os, time
import numpy as np, pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRanker
from dev_env import load_env, ROOT

ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT = os.path.join(ROOT, 'results', 'exp_peruser.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test = ns['train'], ns['test']
fit_idx, val_idx = ns['fit_idx'], ns['val_idx']
y_tr, y_te = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
m2_cols = [c for c in ns['X_train_df'].columns if c not in ('user', 'y')]
F0 = pd.read_parquet(os.path.join(WORK, 'xgb_features.parquet'))
F1 = pd.read_parquet(os.path.join(WORK, 'peruser_features.parquet'))
split = lambda F, s: F[F['_split'] == s].drop(columns='_split').reset_index(drop=True)
XTR = pd.concat([ns['X_train_df'][m2_cols].reset_index(drop=True), split(F0, 'train'), split(F1, 'train')], axis=1)
XTE = pd.concat([ns['X_test_df'][m2_cols].reset_index(drop=True), split(F0, 'test'), split(F1, 'test')], axis=1)
XTR['r_id'], XTE['r_id'] = train['r'].values, test['r'].values
auth = pd.factorize(ns['contributor'])[0]
XTR['a_id'], XTE['a_id'] = auth[train['r'].values], auth[test['r'].values]
roll = [c for c in F0.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
V2 = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop + \
     [c for c in F0.columns if c not in roll + clean_pop + ['_split']]
GROUPS = {g: [c for c in F1.columns if c.startswith(g + '_')] for g in ['tx', 'asp', 'ut', 'ii', 'mf', 'em', 'ct']}
PARAMS = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7,
              colsample_bytree=0.5, reg_lambda=30.0, reg_alpha=0.0)           # the notebook's improved XGBoost
log('train %d (fit %d, val %d), test %d; V2 %d features; new groups %s' % (
    len(train), len(fit_idx), len(val_idx), len(test), len(V2), {g: len(c) for g, c in GROUPS.items()}))


def user_auc(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return float(((g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))).mean())


def scores(p_val, p_te):
    return dict(val_user=user_auc(u_tr[val_idx], y_tr[val_idx], p_val), val_pooled=float(roc_auc_score(y_tr[val_idx], p_val)),
                test_user=user_auc(u_te, y_te, p_te), test_pooled=float(roc_auc_score(y_te, p_te)))


def order(u):
    return np.argsort(u, kind='stable')


def run_xgb(cols, params=PARAMS, rank=False, weight=None, margin=None, seeds=(67,), Xte=None):
    """early stopping on validation users, refit on all training users with that many trees (as exp_xgb.py)"""
    Xte = XTE if Xte is None else Xte
    Xf, Xv = XTR.iloc[fit_idx][cols], XTR.iloc[val_idx][cols]
    wf = None if weight is None else weight[fit_idx]
    mf_, mv_ = (None, None) if margin is None else (margin['fit'], margin['val'])
    if rank:
        of, ov = order(u_tr[fit_idx]), order(u_tr[val_idx])
        m = XGBRanker(objective='rank:pairwise', eval_metric='auc', n_estimators=3000, early_stopping_rounds=100, n_jobs=16,
                      random_state=67, **params)
        m.fit(Xf.iloc[of], y_tr[fit_idx][of], qid=u_tr[fit_idx][of], eval_set=[(Xv.iloc[ov], y_tr[val_idx][ov])],
              eval_qid=[u_tr[val_idx][ov]], verbose=False)
        pv = m.predict(Xv, iteration_range=(0, m.best_iteration + 1))
    else:
        m = XGBClassifier(objective='binary:logistic', eval_metric='auc', n_estimators=3000, early_stopping_rounds=100,
                          n_jobs=16, random_state=67, **params)
        m.fit(Xf, y_tr[fit_idx], sample_weight=wf, base_margin=mf_, eval_set=[(Xv, y_tr[val_idx])],
              base_margin_eval_set=None if mv_ is None else [mv_], verbose=False)
        pv = m.predict(Xv, output_margin=True, base_margin=mv_, iteration_range=(0, m.best_iteration + 1))
    trees, pt = m.best_iteration + 1, []
    for s in seeds:
        if rank:
            oa = order(u_tr)
            mm = XGBRanker(objective='rank:pairwise', n_estimators=trees, n_jobs=16, random_state=s, **params)
            mm.fit(XTR[cols].iloc[oa], y_tr[oa], qid=u_tr[oa])
            pt.append(mm.predict(Xte[cols]))
        else:
            mm = XGBClassifier(objective='binary:logistic', n_estimators=trees, n_jobs=16, random_state=s, **params)
            mm.fit(XTR[cols], y_tr, sample_weight=weight, base_margin=None if margin is None else margin['all'])
            pt.append(mm.predict(Xte[cols], output_margin=True, base_margin=None if margin is None else margin['test']))
    return pv, np.mean(pt, axis=0), trees, mm


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
P = {}


def record(key, name, pv, pt, **extra):
    res[key] = dict(name=name, **scores(pv, pt), **extra)
    P[key] = (pv, pt)
    r = res[key]
    log('%-34s val per-user %.4f pooled %.4f | test per-user %.4f pooled %.4f %s' % (
        name, r['val_user'], r['val_pooled'], r['test_user'], r['test_pooled'], extra or ''))
    json.dump(res, open(OUT, 'w'), indent=1, default=float)


# single new features on validation users: direction-free per-user ROC AUC
single = {}
for c in F1.columns.drop('_split'):
    x = XTR.iloc[val_idx][c].fillna(XTR[c].median()).values
    single[c] = max(user_auc(u_tr[val_idx], y_tr[val_idx], x), user_auc(u_tr[val_idx], y_tr[val_idx], -x))
res['single_val_user_auc'] = dict(sorted(single.items(), key=lambda kv: -kv[1]))
log('best single new features (val per-user):', {c: round(v, 3) for c, v in list(res['single_val_user_auc'].items())[:12]})

pv, pt, n, _ = run_xgb(V2)
record('base', 'V2 (notebook XGBoost, 1 seed)', pv, pt, trees=n)

# feature groups
for g, cols in GROUPS.items():
    pv, pt, n, _ = run_xgb(V2 + cols)
    record('g_' + g, '+ ' + g, pv, pt, trees=n)
ALL = V2 + sum(GROUPS.values(), [])
pv, pt, n, m_all = run_xgb(ALL)
gain = pd.Series(m_all.get_booster().get_score(importance_type='gain')).reindex(ALL).fillna(0)
record('g_all', '+ every new group', pv, pt, trees=n, top_gain=(gain / gain.sum()).sort_values(ascending=False).head(15).round(4).to_dict())
keep = [g for g in GROUPS if res['g_' + g]['val_user'] > res['base']['val_user']]
BEST = V2 + sum((GROUPS[g] for g in keep), [])
pv, pt, n, _ = run_xgb(BEST)
record('g_best', '+ groups that help on validation (%s)' % '+'.join(keep), pv, pt, trees=n)
FEATS = ALL if res['g_all']['val_user'] >= res['g_best']['val_user'] else BEST
log('feature set for the training changes: %d features' % len(FEATS))

# training changes
ucols = [c for c in FEATS if XTR.groupby(u_tr)[c].nunique(dropna=False).max() <= 1]
log('user-constant features: %d (%s)' % (len(ucols), ucols[:10]))
Xu = XTR[ucols].fillna(XTR[ucols].median())
mu, sd = Xu.iloc[fit_idx].mean(), Xu.iloc[fit_idx].std() + 1e-9
lr_fit = LogisticRegression(C=1.0, max_iter=2000).fit((Xu.iloc[fit_idx] - mu) / sd, y_tr[fit_idx])
mu_a, sd_a = Xu.mean(), Xu.std() + 1e-9
lr_all = LogisticRegression(C=1.0, max_iter=2000).fit((Xu - mu_a) / sd_a, y_tr)
Xu_te = XTE[ucols].fillna(XTR[ucols].median())
margin = dict(fit=lr_fit.decision_function((Xu.iloc[fit_idx] - mu) / sd), val=lr_fit.decision_function((Xu.iloc[val_idx] - mu) / sd),
              all=lr_all.decision_function((Xu - mu_a) / sd_a), test=lr_all.decision_function((Xu_te - mu_a) / sd_a))
pv, pt, n, _ = run_xgb(FEATS, margin=margin)
record('t_offset', 'user offset (base margin)', pv, pt, trees=n)
pv, pt, n, _ = run_xgb([c for c in FEATS if c not in ucols])
record('t_no_user_const', 'no user-constant features', pv, pt, trees=n)
both = pd.Series(y_tr).groupby(u_tr).transform(lambda s: 0 < s.sum() < len(s)).values
for wb in (3.0, 10.0):
    w = np.where(both, wb, 1.0)
    pv, pt, n, _ = run_xgb(FEATS, weight=w)
    record('t_weight%d' % wb, 'users with both classes x%d' % wb, pv, pt, trees=n)
pv_r, pt_r, n, _ = run_xgb(FEATS, rank=True)
record('t_rank', 'pairwise ranking within users', pv_r, pt_r, trees=n)
pv_c, pt_c = P['g_all'] if FEATS is ALL else P['g_best']
zs = lambda a, ref: (a - ref.mean()) / ref.std()
best_l = max(np.linspace(0, 3, 13), key=lambda l: user_auc(u_tr[val_idx], y_tr[val_idx], zs(pv_c, pv_c) + l * zs(pv_r, pv_r)))
record('t_hybrid', 'classifier + %.2f x ranker' % best_l, zs(pv_c, pv_c) + best_l * zs(pv_r, pv_r), zs(pt_c, pv_c) + best_l * zs(pt_r, pv_r), weight=float(best_l))

# the every-rating model (V3) with its running statistics frozen at the end of the history, as the app would score
V3 = V2 + roll
frozen = lambda X: X.assign(roll_n=np.log1p(10.0), roll_mean=X['u_mean_rating'], roll_frac_dis=X['u_n_disliked'] / 10.0,
                            roll_last5=X['u_last3'])
pv, pt, n, mm = run_xgb(V3)
record('t_v3', 'every earlier rating (V3), as trained', pv, pt, trees=n)
Xv_fz = frozen(XTR.iloc[val_idx])
m_v = XGBClassifier(objective='binary:logistic', eval_metric='auc', n_estimators=3000, early_stopping_rounds=100, n_jobs=16,
                    random_state=67, **PARAMS).fit(XTR.iloc[fit_idx][V3], y_tr[fit_idx], eval_set=[(XTR.iloc[val_idx][V3], y_tr[val_idx])], verbose=False)
record('t_v3_frozen', 'V3, running statistics frozen', m_v.predict_proba(Xv_fz[V3], iteration_range=(0, m_v.best_iteration + 1))[:, 1],
       mm.predict_proba(frozen(XTE)[V3])[:, 1], trees=n)

# other learners on the same features
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
LGB = dict(learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.5,
           reg_lambda=30.0, n_estimators=3000, verbose=-1, n_jobs=16)
m = lgb.LGBMClassifier(random_state=67, metric='auc', **LGB).fit(XTR.iloc[fit_idx][FEATS], y_tr[fit_idx], eval_set=[(XTR.iloc[val_idx][FEATS], y_tr[val_idx])],
                                                   eval_metric='auc', callbacks=[lgb.early_stopping(100, verbose=False)])
n = m.best_iteration_
mm = lgb.LGBMClassifier(random_state=67, **dict(LGB, n_estimators=n)).fit(XTR[FEATS], y_tr)
record('l_lgb', 'LightGBM', m.predict_proba(XTR.iloc[val_idx][FEATS], num_iteration=n)[:, 1], mm.predict_proba(XTE[FEATS])[:, 1], trees=n)
of, ov, oa = order(u_tr[fit_idx]), order(u_tr[val_idx]), order(u_tr)
gsize = lambda u: pd.Series(u).groupby(u, sort=False).size().values
m = lgb.LGBMRanker(objective='lambdarank', random_state=67, **LGB).fit(
    XTR.iloc[fit_idx][FEATS].iloc[of], y_tr[fit_idx][of], group=gsize(u_tr[fit_idx][of]),
    eval_set=[(XTR.iloc[val_idx][FEATS].iloc[ov], y_tr[val_idx][ov])], eval_group=[gsize(u_tr[val_idx][ov])], eval_at=[10],
    callbacks=[lgb.early_stopping(100, verbose=False)])
n = max(m.best_iteration_, 50)
mm = lgb.LGBMRanker(objective='lambdarank', random_state=67, **dict(LGB, n_estimators=n)).fit(XTR[FEATS].iloc[oa], y_tr[oa], group=gsize(u_tr[oa]))
record('l_lgb_rank', 'LightGBM lambdarank', m.predict(XTR.iloc[val_idx][FEATS], num_iteration=n), mm.predict(XTE[FEATS]), trees=n)
CB = FEATS + ['r_id', 'a_id']
cat = [CB.index('r_id'), CB.index('a_id')]
cbp = lambda X, y=None: Pool(X[CB].astype({'r_id': str, 'a_id': str}), y, cat_features=cat)
m = CatBoostClassifier(iterations=3000, learning_rate=0.08, depth=6, l2_leaf_reg=10, eval_metric='AUC', od_type='Iter', od_wait=100,
                       random_seed=67, thread_count=16, verbose=False).fit(cbp(XTR.iloc[fit_idx], y_tr[fit_idx]), eval_set=cbp(XTR.iloc[val_idx], y_tr[val_idx]))
n = m.get_best_iteration() + 1
mm = CatBoostClassifier(iterations=n, learning_rate=0.08, depth=6, l2_leaf_reg=10, random_seed=67, thread_count=16, verbose=False).fit(cbp(XTR, y_tr))
record('l_cat', 'CatBoost + recipe and author IDs', m.predict_proba(cbp(XTR.iloc[val_idx]))[:, 1], mm.predict_proba(cbp(XTE))[:, 1], trees=n)

# average of the learners, on within-set ranks; weights chosen on validation
rk = lambda a: pd.Series(a).rank(pct=True).values
cands = ['g_all' if FEATS is ALL else 'g_best', 't_rank', 'l_lgb', 'l_lgb_rank', 'l_cat', 't_offset']
grid = [w for w in np.array(np.meshgrid(*[[0, 1, 2]] * len(cands))).reshape(len(cands), -1).T if w.sum() > 0]
best_w = max(grid, key=lambda w: user_auc(u_tr[val_idx], y_tr[val_idx], sum(wi * rk(P[c][0]) for wi, c in zip(w, cands))))
record('ens', 'average of learners ' + str(dict(zip(cands, best_w.tolist()))),
       sum(wi * rk(P[c][0]) for wi, c in zip(best_w, cands)), sum(wi * rk(P[c][1]) for wi, c in zip(best_w, cands)))

# final: the best variant on validation, against the notebook's model (V2, 5 seeds), user-level bootstrap on test
def boot_diff(p_new, p_old, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    users = np.unique(u_te)
    pos = pd.Series(np.arange(len(u_te))).groupby(u_te).apply(np.array).reindex(users).values
    d = pd.DataFrame({'u': u_te, 'y': y_te, 'a': p_new, 'b': p_old})
    per = d.groupby('u').apply(lambda g: roc_auc_score(g['y'], g['a']) - roc_auc_score(g['y'], g['b'])
                               if 0 < g['y'].sum() < len(g) else np.nan).reindex(users).values
    out_p, out_u = [], []
    for _ in range(n):
        s = rng.integers(0, len(users), len(users))
        idx = np.concatenate(pos[s])
        out_p.append(roc_auc_score(y_te[idx], p_new[idx]) - roc_auc_score(y_te[idx], p_old[idx]))
        out_u.append(np.nanmean(per[s]))
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(pooled=float(roc_auc_score(y_te, p_new) - roc_auc_score(y_te, p_old)), pooled_ci=q(out_p),
                per_user=float(np.nanmean(per)), per_user_ci=q(out_u))


v2x5 = np.load(os.path.join(WORK, 'xgb_test_preds.npy'))[5]
assert abs(user_auc(u_te, y_te, v2x5) - 0.6597) < 0.001
best = max(P, key=lambda k: res[k]['val_user'])
log('best on validation: %s (%s)' % (best, res[best]['name']))
res['final'] = dict(choice=best, name=res[best]['name'], vs_notebook_v2x5=boot_diff(P[best][1], v2x5),
                    base_vs_notebook=boot_diff(P['base'][1], v2x5))
if best == 'g_all' or best == 'g_best':
    pv, pt, n, _ = run_xgb(FEATS, seeds=(67, 1, 2, 3, 4))
    record('final5', res[best]['name'] + ', 5 seeds', pv, pt, trees=n)
    res['final']['seeds5_vs_notebook_v2x5'] = boot_diff(pt, v2x5)
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(WORK, 'peruser_test_preds.npy'), np.vstack([P[k][1] for k in P]))
json.dump(list(P), open(os.path.join(WORK, 'peruser_test_preds_keys.json'), 'w'))
log('final:', json.dumps(res['final'], default=float))
log('done')
