# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Does a within-user ranking objective improve per-user AUC? Same features, same splits as Armand's XGBoost.
import numpy as np, pandas as pd, time
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRanker
from dev_env import load_env
ns = load_env()
tr, te, cols = ns['X_train_df'], ns['X_test_df'], ns['feature_cols']
fit, val = tr.iloc[ns['fit_idx']], tr.iloc[ns['val_idx']]

def per_user_auc(df, p):
    d = pd.DataFrame({'u': df['user'].values, 'y': df['y'].values == 1, 'p': p})
    a = [roc_auc_score(g['y'], g['p']) for _, g in d.groupby('u') if g['y'].nunique() == 2]
    return np.mean(a), len(a)

def report(name, p_val, p_te):
    pu_v, _ = per_user_auc(val, p_val); pu_t, n = per_user_auc(te, p_te)
    print('%-34s val per-user %.3f | test per-user %.3f (%d users)  pooled %.3f' % (name, pu_v, pu_t, n, roc_auc_score(te['y'] == 1, p_te)), flush=True)

# 1) Armand's classifier as is (from the notebook)
report('XGBoost classifier (Armand)', ns['val_prob'], ns['test_prob'])

# 2) ranker: pairwise loss inside each user, so knowing "this user rates low" earns nothing
fit_s = fit.sort_values('user', kind='stable')
for n_est in [100, 300, 600]:
    t = time.time()
    r = XGBRanker(objective='rank:pairwise', n_estimators=n_est, learning_rate=0.1, max_depth=5, reg_lambda=10.0,
                  tree_method='hist', random_state=67)
    r.fit(fit_s[cols], (fit_s['y'] == 1).astype(int), qid=fit_s['user'])
    report('XGBoost ranker, %d trees (%.0fs)' % (n_est, time.time() - t), r.predict(val[cols]), r.predict(te[cols]))

# 3) same classifier but without user-only features (they cannot help within a user)
user_only = ['u_mean_rating', 'u_frac_5', 'u_n_disliked']
cols2 = [c for c in cols if c not in user_only]
c2 = XGBClassifier(objective='binary:logistic', n_estimators=98, learning_rate=0.1, max_depth=5, reg_lambda=10.0,
                   tree_method='hist', random_state=67)
c2.fit(fit[cols2], (fit['y'] == 1).astype(int))
report('classifier without user-only features', c2.predict_proba(val[cols2])[:, 1], c2.predict_proba(te[cols2])[:, 1])
