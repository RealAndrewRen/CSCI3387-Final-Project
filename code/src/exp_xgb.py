# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Can XGBoost (our best liked-vs-disliked model) be improved? Same rows, split and validation users as Milestone 2.
  V0  Milestone 2's XGBoost as it is
  V1  the same features, settings tuned on validation users (random search, validation ROC AUC)
  V1c Milestone 2's features with popularity from a pool without target ratings (no leave-one-out)
  V2  + new features from the same information (first 10 ratings, other users' ratings): spread of the user's stars,
      their last 3, time since the history, the recipe's mean stars and spread, the author's like rate, co-raters
      (users who liked / disliked the same history recipes), recipe age; tuned
  V3  V2 + the user's running statistics over EVERY earlier rating (what an app would know), tuned
  V4  the best of V2/V3 averaged over 5 seeds
Every model is refit on all training users with the validation-chosen tree count, as Milestone 2 does.
usage: python exp_xgb.py [--configs N]"""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score
from xgboost import XGBClassifier
from dev_env import load_env, ROOT

N_CONFIGS = int(sys.argv[sys.argv.index('--configs') + 1]) if '--configs' in sys.argv else 20
OUT = os.path.join(ROOT, 'results', 'exp_xgb.json')
FEAT = os.path.join(ROOT, 'results', 'dev_work', 'xgb_features.parquet')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
ratings, pool, train, test = ns['ratings'], ns['pop_ratings'], ns['train'], ns['test']
Xtr0, Xte0 = ns['X_train_df'], ns['X_test_df']
m2_cols = [c for c in Xtr0.columns if c not in ('user', 'y')]
fit_idx, val_idx = ns['fit_idx'], ns['val_idx']
n_rec, n_users, k = ns['n_recipes'], ns['n_users'], ns['k']
y_tr = (train['y'].values == 1).astype(int)
y_te = (test['y'].values == 1).astype(int)
u_tr, u_te = train['u'].values, test['u'].values
log('rows: train %d (fit %d, val %d), test %d; M2 features %d' % (len(train), len(fit_idx), len(val_idx), len(test), len(m2_cols)))

day = lambda s: (pd.to_datetime(s) - pd.Timestamp('1999-01-01')).dt.days.values if isinstance(s, pd.Series) else \
    (pd.to_datetime(pd.Series(s)) - pd.Timestamp('1999-01-01')).dt.days.values


def new_features():
    UR = ns['user_ratings']
    hist = UR[UR['rank'] < k]
    contributor = ns['contributor']
    auth_id = pd.factorize(contributor)[0]
    sub = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
    posted = day(sub.loc[ns['recipes']['id'].values, 'submitted'].reset_index(drop=True))
    tag_n = np.asarray(ns['tags_01'].sum(axis=1)).ravel()

    # the user's first 10 ratings
    g = hist.groupby('u')
    hu = pd.DataFrame({'u_std': g['rating'].std(ddof=0), 'u_last3': g['rating'].apply(lambda s: s.values[-3:].mean()),
                       'u_frac_low': g['rating'].apply(lambda s: (s.values <= 2).mean()),
                       'u_n_liked_hist': g['y'].apply(lambda s: (s.values == 1).sum())}).reindex(np.arange(n_users))
    hist_days = day(hist['date'].reset_index(drop=True))
    hd = pd.DataFrame({'u': hist['u'].values, 'd': hist_days}).groupby('u')['d'].agg(['min', 'max']).reindex(np.arange(n_users))

    # The recipe and its author among other users, from a pool that holds no target rating at all: Milestone 2's
    # pool (every non-test user) minus the training targets. Leave-one-out on a pool that holds the targets leaks the
    # label: within a recipe, the lower the leave-one-out average, the higher the row's own rating (a first version
    # did that and reached validation ROC AUC 0.84 but test 0.71).
    pool = ns['pop_ratings']
    assert train.index.isin(pool.index).all()
    pool = pool.drop(index=train.index)
    pr, ps = pool['r'].values, pool['rating'].values.astype(float)
    cnt, s1, s2 = (np.bincount(pr, w, minlength=n_rec) for w in (None, ps, ps ** 2))
    cnt = cnt.astype(float)
    a_cnt = np.bincount(auth_id[pr], minlength=auth_id.max() + 1).astype(float)
    a_like = np.bincount(auth_id[pr], (pool['y'].values == 1).astype(float), minlength=auth_id.max() + 1)
    gm, prior = ps.mean(), (pool['y'].values == 1).mean()
    a_recipes = np.bincount(auth_id, minlength=auth_id.max() + 1)

    # co-raters: pool users who liked (disliked) the same history recipes as the user
    pu = pd.factorize(pool['user_id'])[0]
    n_pool = pu.max() + 1
    L = sparse.csr_matrix(((pool['y'].values == 1).astype(np.float32), (pu, pr)), shape=(n_pool, n_rec))
    D = sparse.csr_matrix(((pool['y'].values == -1).astype(np.float32), (pu, pr)), shape=(n_pool, n_rec))
    A = sparse.csr_matrix((np.ones(len(pr), np.float32), (pu, pr)), shape=(n_pool, n_rec))
    M_like = (ns['H_like'].astype(np.float32) @ L.T).tocsr()
    M_dis = (ns['H_dislike'].astype(np.float32) @ D.T).tocsr()
    LcT, AcT = L.T.tocsr(), A.T.tocsr()
    del L, D, A
    log('co-rater matrices: %d and %d nonzeros' % (M_like.nnz, M_dis.nnz))

    def rowdot(M, B, u, r, chunk=40000):
        out = np.empty(len(u))
        for i in range(0, len(u), chunk):
            out[i:i + chunk] = np.asarray(M[u[i:i + chunk]].multiply(B[r[i:i + chunk]]).sum(axis=1)).ravel()
        return out

    # running statistics over every earlier rating (V3 only)
    UR = UR.sort_values(['u', 'rank'])
    gr = UR.groupby('u')
    run_n = gr.cumcount().values
    run_sum = gr['rating'].cumsum().values - UR['rating'].values
    run_dis = gr['y'].apply(lambda s: (s == -1).cumsum()).values - (UR['y'].values == -1)
    last5 = gr['rating'].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()).values
    run = pd.DataFrame({'roll_n': np.log1p(run_n), 'roll_mean': run_sum / np.maximum(run_n, 1),
                        'roll_frac_dis': run_dis / np.maximum(run_n, 1), 'roll_last5': last5}, index=UR.index)

    p_like = np.bincount(pr, (pool['y'].values == 1).astype(float), minlength=n_rec)

    def build(df):
        u, r = df['u'].values, df['r'].values
        t = day(df['date'].reset_index(drop=True))
        X = pd.DataFrame(index=np.arange(len(df)))
        X['u_std'], X['u_last3'], X['u_frac_low'] = hu['u_std'].values[u], hu['u_last3'].values[u], hu['u_frac_low'].values[u]
        X['u_hist_span'] = hd['max'].values[u] - hd['min'].values[u]
        X['t_since_hist'] = t - hd['max'].values[u]
        X['t_position'] = df['rank'].values - k
        X['t_year'] = t / 365.25
        c, S1, S2 = cnt[r], s1[r], s2[r]
        X['pop_like_rate_clean'] = (p_like[r] + 10 * prior) / (c + 10)       # Milestone 2's popularity, clean pool
        X['pop_log_count_clean'] = np.log1p(c)
        X['r_mean_stars'] = (S1 + 5 * gm) / (c + 5)
        X['r_std_stars'] = np.where(c > 1, np.sqrt(np.clip(S2 / np.maximum(c, 1) - (S1 / np.maximum(c, 1)) ** 2, 0, None)), np.nan)
        a = auth_id[r]
        X['a_like_rate'] = (a_like[a] + 10 * prior) / (a_cnt[a] + 10)
        X['a_log_ratings'] = np.log1p(a_cnt[a])
        X['a_log_recipes'] = np.log1p(a_recipes[a])
        X['r_age_days'] = t - posted[r]
        X['r_n_tags'] = tag_n[r]
        cl, cr = rowdot(M_like, LcT, u, r), rowdot(M_like, AcT, u, r)
        X['cf_like_rate'], X['cf_log_n'] = (cl + 10 * prior) / (cr + 10), np.log1p(cr)
        dl, dr = rowdot(M_dis, LcT, u, r), rowdot(M_dis, AcT, u, r)
        X['cfd_like_rate'], X['cfd_log_n'] = (dl + 10 * prior) / (dr + 10), np.log1p(dr)
        X = pd.concat([X, run.loc[df.index].reset_index(drop=True)], axis=1)
        return X.astype(np.float32)

    return build(train), build(test)


if os.path.exists(FEAT):
    F = pd.read_parquet(FEAT)
    Ftr, Fte = F[F['_split'] == 'train'].drop(columns='_split').reset_index(drop=True), F[F['_split'] == 'test'].drop(columns='_split').reset_index(drop=True)
    log('features loaded from cache')
else:
    Ftr, Fte = new_features()
    pd.concat([Ftr.assign(_split='train'), Fte.assign(_split='test')], ignore_index=True).to_parquet(FEAT)
    log('features built: %d new' % Ftr.shape[1])
roll_cols = [c for c in Ftr.columns if c.startswith('roll_')]
clean_pop = ['pop_like_rate_clean', 'pop_log_count_clean']
hist_cols = [c for c in Ftr.columns if c not in roll_cols + clean_pop]
m2_clean = [c for c in m2_cols if c not in ('pop_like_rate', 'pop_log_count')] + clean_pop
XTR = pd.concat([Xtr0[m2_cols].reset_index(drop=True), Ftr], axis=1)
XTE = pd.concat([Xte0[m2_cols].reset_index(drop=True), Fte], axis=1)


def user_auc(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return float(((g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))).mean())


M2_PARAMS = dict(n_estimators=1000, learning_rate=0.1, max_depth=5, reg_lambda=10.0, tree_method='hist', random_state=67)


def fit_val(cols, params, metric='auc', stop=100):
    m = XGBClassifier(objective='binary:logistic', eval_metric=metric, early_stopping_rounds=stop, n_jobs=16, **params)
    m.fit(XTR.iloc[fit_idx][cols], y_tr[fit_idx], eval_set=[(XTR.iloc[val_idx][cols], y_tr[val_idx])], verbose=False)
    return m


def search(cols, n, seed):
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n):
        p = dict(n_estimators=3000, tree_method='hist', random_state=67,
                 learning_rate=float(rng.choice([0.03, 0.05, 0.1])), max_depth=int(rng.choice([4, 5, 6, 7, 8, 10])),
                 min_child_weight=float(rng.choice([1, 5, 20, 50, 100])), subsample=float(rng.choice([0.7, 0.85, 1.0])),
                 colsample_bytree=float(rng.choice([0.5, 0.7, 0.9, 1.0])), reg_lambda=float(rng.choice([1, 10, 30, 100])),
                 reg_alpha=float(rng.choice([0, 1, 5])))
        t = time.time()
        m = fit_val(cols, p)
        auc = m.best_score
        log('  config %2d: val ROC AUC %.4f (%d trees, %.0fs) %s' % (i, auc, m.best_iteration + 1, time.time() - t,
            {k: v for k, v in p.items() if k not in ('n_estimators', 'tree_method', 'random_state')}))
        if best is None or auc > best[0]:
            best = (auc, p, m)
    return best


def evaluate(name, cols, params, val_model, seeds=(67,)):
    """refit on every training user with the chosen tree count; test metrics; threshold chosen on validation"""
    vp = val_model.predict_proba(XTR.iloc[val_idx][cols], iteration_range=(0, val_model.best_iteration + 1))[:, 1]
    ths = np.linspace(0.3, 0.97, 68)
    th = ths[int(np.argmax([f1_score(y_tr[val_idx], vp >= t, average='macro') for t in ths]))]
    probs = []
    for s in seeds:
        p = dict(params, n_estimators=val_model.best_iteration + 1, random_state=s)
        m = XGBClassifier(objective='binary:logistic', n_jobs=16, **p).fit(XTR[cols], y_tr)
        probs.append(m.predict_proba(XTE[cols])[:, 1])
    tp = np.mean(probs, axis=0)
    gain = pd.Series(m.get_booster().get_score(importance_type='gain')).reindex(cols).fillna(0)
    row = dict(name=name, n_features=len(cols), trees=int(val_model.best_iteration + 1), seeds=len(seeds),
               val_auc=float(roc_auc_score(y_tr[val_idx], vp)), val_user_auc=user_auc(u_tr[val_idx], y_tr[val_idx], vp),
               test_auc=float(roc_auc_score(y_te, tp)), test_user_auc=user_auc(u_te, y_te, tp),
               test_ap_disliked=float(average_precision_score(1 - y_te, 1 - tp)), threshold=float(th),
               test_macro_f1=float(f1_score(y_te, tp >= th, average='macro')),
               test_bal_acc=float(balanced_accuracy_score(y_te, tp >= th)),
               params={k: v for k, v in params.items() if k not in ('n_estimators', 'tree_method')},
               top_gain=(gain / gain.sum()).sort_values(ascending=False).head(12).round(4).to_dict())
    log('%s: test ROC AUC %.4f, per-user %.4f, disliked AP %.4f, macro F1 %.4f (val %.4f)' % (
        name, row['test_auc'], row['test_user_auc'], row['test_ap_disliked'], row['test_macro_f1'], row['val_auc']))
    return row, tp


def boot_diff(p_new, p_old, n=500, seed=0):
    """user-level bootstrap of the test ROC AUC difference (pooled and per-user)"""
    rng = np.random.default_rng(seed)
    users = np.unique(u_te)
    pos = pd.Series(np.arange(len(u_te))).groupby(u_te).apply(np.array).reindex(users).values
    d = pd.DataFrame({'u': u_te, 'y': y_te, 'a': p_new, 'b': p_old})
    per = d.groupby('u').apply(lambda g: (roc_auc_score(g['y'], g['a']) - roc_auc_score(g['y'], g['b']))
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


res = json.load(open(OUT)) if os.path.exists(OUT) else {}
rows, preds = {}, {}
v0 = fit_val(m2_cols, M2_PARAMS, metric='logloss', stop=50)
rows['V0'], preds['V0'] = evaluate('Milestone 2 XGBoost', m2_cols, M2_PARAMS, v0)

# which new features carry signal alone? (validation users, direction-free per-user and pooled ROC AUC)
single = {}
for c in hist_cols + roll_cols:
    x = XTR.iloc[val_idx][c].fillna(XTR[c].median()).values
    a = roc_auc_score(y_tr[val_idx], x)
    single[c] = dict(pooled=float(max(a, 1 - a)), per_user=float(max(user_auc(u_tr[val_idx], y_tr[val_idx], x),
                                                                  user_auc(u_tr[val_idx], y_tr[val_idx], -x))))
log('single new features (val):', json.dumps({c: round(v['pooled'], 3) for c, v in single.items()}))

# the popularity fix alone: Milestone 2's features and settings, popularity from the clean pool
v1c = fit_val(m2_clean, M2_PARAMS, metric='logloss', stop=50)
rows['V1c'], preds['V1c'] = evaluate('M2 features, popularity without targets', m2_clean, M2_PARAMS, v1c)
rows['V1c']['vs_V0'] = boot_diff(preds['V1c'], preds['V0'])
log('  V1c - V0: pooled %+.4f %s' % (rows['V1c']['vs_V0']['pooled'], np.round(rows['V1c']['vs_V0']['pooled_ci'], 4)))

COLS = {'V1': m2_cols, 'V2': m2_clean + hist_cols, 'V3': m2_clean + hist_cols + roll_cols}
for key, name, seed in [('V1', 'M2 features, tuned', 1),
                        ('V2', '+ new features (first 10 ratings), tuned', 2),
                        ('V3', '+ every earlier rating, tuned', 3)]:
    cols = COLS[key]
    log('search %s (%d configs, %d features)' % (key, N_CONFIGS, len(cols)))
    auc, p, m = search(cols, N_CONFIGS, seed)
    rows[key], preds[key] = evaluate(name, cols, p, m)
    rows[key]['vs_V0'] = boot_diff(preds[key], preds['V0'])
    log('  %s - V0: pooled %+.4f %s, per-user %+.4f %s' % (key, rows[key]['vs_V0']['pooled'], np.round(rows[key]['vs_V0']['pooled_ci'], 4),
                                                       rows[key]['vs_V0']['per_user'], np.round(rows[key]['vs_V0']['per_user_ci'], 4)))
    json.dump(dict(rows=rows, single=single), open(OUT, 'w'), indent=1, default=float)

for key in ['V2', 'V3']:
    cols = COLS[key]
    p = dict(rows[key]['params'], n_estimators=3000, tree_method='hist')
    m = fit_val(cols, p)
    rows[key + 'x5'], preds[key + 'x5'] = evaluate(rows[key]['name'] + ', 5 seeds', cols, p, m, seeds=(67, 1, 2, 3, 4))
    rows[key + 'x5']['vs_V0'] = boot_diff(preds[key + 'x5'], preds['V0'])
json.dump(dict(rows=rows, single=single, minutes=(time.time() - T0) / 60), open(OUT, 'w'), indent=1, default=float)
np.save(os.path.join(ROOT, 'results', 'dev_work', 'xgb_test_preds.npy'), np.vstack([preds[k] for k in rows]))
log('done; wrote', OUT)
