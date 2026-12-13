# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (Milestone 2 feedback): how much data do we need, and why a binary label?
1. Learning curves. The like model (Milestone 2's XGBoost, same settings and features) and the robust choice model
   are refit on a random share of the fitting USERS (2% ... 100%; validation and test users never change), and
   scored on the same test users: pooled and per-user ROC AUC for liking, average HR@10 over the three choice tests.
2. Star ratings instead of liked/disliked. An XGBoost regressor on the same features predicts the 1-5 stars. We
   report its RMSE against the user's mean rating, and how well its predicted stars rank liked above disliked.
usage: python exp_learning_curve.py      (CPU; about 45 minutes; writes ../results/exp_learning_curve.json)"""
import json, os, time
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
from dev_env import load_env
import pref_data
from pref_lab import make_split, user_auc
import choice_lab as cl
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
SMOKE = os.environ.get('SMOKE') == '1'
FRACS = [0.05, 1.0] if SMOKE else [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]
SEEDS = [0] if SMOKE else [0, 1, 2]
ns = load_env()
M2 = dict(n_estimators=1000, learning_rate=0.1, max_depth=5, reg_lambda=10.0, early_stopping_rounds=50,
          tree_method='hist', random_state=67, n_jobs=8)      # Milestone 2's XGBoost (cell 15)

# ---- 1a. like model vs share of fitting users -------------------------------------------------------------------
train, test = ns['train'], ns['test']
Xf, Xv, Xt = ns['X_fit'], ns['X_val'], ns['X_test']
yf = train['y'].values[ns['fit_idx']] == 1
yv = train['y'].values[ns['val_idx']] == 1
yt = test['y'].values == 1
uf, ut = train['u'].values[ns['fit_idx']], test['u'].values
fit_users = np.unique(uf)
like_rows = []
for frac in FRACS:
    for seed in (SEEDS if frac < 1 else [0]):
        keep_u = np.random.default_rng(seed).choice(fit_users, max(1, round(frac * len(fit_users))), replace=False)
        k = np.isin(uf, keep_u)
        m = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **M2).fit(
            Xf[k], yf[k], eval_set=[(Xv, yv)], verbose=False)
        p = m.predict_proba(Xt)[:, 1]
        like_rows.append({'share of fitting users': frac, 'seed': seed, 'users': len(keep_u), 'rows': int(k.sum()),
                          'ROC AUC': roc_auc_score(yt, p), 'per-user ROC AUC': user_auc(ut, yt, p)})
        log('like model %4.0f%% of users (%d rows): AUC %.3f, per-user %.3f' % (
            100 * frac, k.sum(), like_rows[-1]['ROC AUC'], like_rows[-1]['per-user ROC AUC']))
like = pd.DataFrame(like_rows)

# ---- 2. star ratings: regression on the same features -----------------------------------------------------------
sf = train['rating'].values[ns['fit_idx']].astype(float)
sv = train['rating'].values[ns['val_idx']].astype(float)
st = test['rating'].values.astype(float)
reg = XGBRegressor(objective='reg:squarederror', eval_metric='rmse', **M2).fit(Xf, sf, eval_set=[(Xv, sv)], verbose=False)
pred = np.clip(reg.predict(Xt), 1, 5)
clf = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **M2).fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
pc = clf.predict_proba(Xt)[:, 1]
rmse = lambda a: float(np.sqrt(np.mean((a - st) ** 2)))
stars = {'RMSE, XGBoost regressor': rmse(pred),
         'RMSE, user mean rating': rmse(Xt['u_mean_rating'].values),
         'RMSE, overall mean': rmse(np.full(len(st), sf.mean())),
         'ROC AUC liked, from predicted stars': roc_auc_score(yt, pred),
         'per-user ROC AUC liked, from predicted stars': user_auc(ut, yt, pred),
         'ROC AUC liked, classifier': roc_auc_score(yt, pc),
         'per-user ROC AUC liked, classifier': user_auc(ut, yt, pc),
         'share of test ratings that are 5 stars': float(np.mean(st == 5)),
         'share of test ratings that are 4 stars': float(np.mean(st == 4))}
for k, v in stars.items():
    log('%-48s %.3f' % (k, v))

# ---- 1b. robust choice model vs share of training users ---------------------------------------------------------
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values)
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=sub_day)
seen = {}
orig = cl.choice_features
def spy(C_, u, rank, tday, cand, **kw):                   # training_rows does not return the user of each row
    seen['u'] = np.asarray(u)
    return orig(C_, u, rank, tday, cand, **kw)
cl.choice_features = spy
TR = cl.training_rows(C, 3, 3, 2)
cl.choice_features = orig
TR_u = seen['u']
assert len(TR_u) == len(TR['y'])
honest = [c for c in TR['X'].columns if c not in cl.LATER_DATA]
ev = cl.eval_sets(C, S['is_test'], n_pos=2000 if SMOKE else 8000, seed=1)
log('choice context, %d training rows and the test sets built' % len(TR_u))
tr_users = np.unique(TR_u[~TR['val']])
choice_rows = []
for frac in FRACS:
    for seed in (SEEDS[:2] if frac < 1 else [0]):
        keep_u = np.random.default_rng(seed).choice(tr_users, max(1, round(frac * len(tr_users))), replace=False)
        k = TR['val'] | np.isin(TR_u, keep_u)
        sub = {'X': TR['X'][k], 'y': TR['y'][k], 'kind': TR['kind'][k], 'val': TR['val'][k]}
        m = cl.fit_choice(sub, honest, ('uniform', 'popular', 'any'))
        res = cl.evaluate(ev, {'robust': cl.model_scorer(m)}, n_boot=50, segments=False)
        hr = dict(zip(res['test'], res['HR@10']))
        choice_rows.append({'share of training users': frac, 'seed': seed, 'users': len(keep_u),
                            'rows': int((k & ~TR['val']).sum()), **{'HR@10 ' + t: h for t, h in hr.items()},
                            'average HR@10': float(np.mean(list(hr.values())))})
        log('choice model %4.0f%% of users: average HR@10 %.3f' % (100 * frac, choice_rows[-1]['average HR@10']))
choice = pd.DataFrame(choice_rows)

pd.set_option('display.width', 200)
print(like.groupby('share of fitting users')[['users', 'ROC AUC', 'per-user ROC AUC']].agg(['mean', 'std']).round(3).to_string())
print(choice.groupby('share of training users')[['users', 'average HR@10']].agg(['mean', 'std']).round(3).to_string())
json.dump({'like': like.to_dict('records'), 'choice': choice.to_dict('records'), 'stars': stars,
           'minutes': (time.time() - T0) / 60},
          open('../results/exp_learning_curve%s.json' % ('_smoke' if SMOKE else ''), 'w'), indent=1, default=float)
log('done')
