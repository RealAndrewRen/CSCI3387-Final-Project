# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Train XGBoost to predict "chosen to cook" (hidden later recipe) vs popularity-matched unrated recipes.
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from dev_env import load_env
ns = load_env()
pop, mf = ns['pop_ratings'], ns['make_features']
rated = set(zip(ns['user_ratings']['u'], ns['user_ratings']['r']))
rng = np.random.default_rng(0)

def build(rows, own_rating_in_pop):
    pos = rows[['u', 'r', 'y']].copy()
    neg = pd.DataFrame({'u': pos['u'].values, 'r': rng.choice(pop['r'].values, size=len(pos)), 'y': 0})
    neg = neg[[(a, b) not in rated for a, b in zip(neg['u'], neg['r'])]]
    Xp = mf(pos, leave_one_out=own_rating_in_pop)       # remove the user's own rating from popularity features
    Xn = mf(neg, leave_one_out=False)
    X = pd.concat([Xp, Xn], ignore_index=True)
    return X, np.r_[np.ones(len(Xp)), np.zeros(len(Xn))], np.r_[pos['u'].values, neg['u'].values]

train, test = ns['train'], ns['test']
fit_users = set(train.iloc[ns['fit_idx']]['u'])
Xtr, ytr, utr = build(train, True)
Xte, yte, ute = build(test, False)
is_fit = np.isin(utr, list(fit_users))
m = XGBClassifier(objective='binary:logistic', n_estimators=1000, learning_rate=0.1, max_depth=5, reg_lambda=10.0,
                  tree_method='hist', random_state=67, early_stopping_rounds=50, eval_metric='logloss')
m.fit(Xtr[is_fit], ytr[is_fit], eval_set=[(Xtr[~is_fit], ytr[~is_fit])], verbose=False)
p = m.predict_proba(Xte)[:, 1]
d = pd.DataFrame({'u': ute, 'y': yte, 'p': p})
pu = np.mean([roc_auc_score(g['y'], g['p']) for _, g in d.groupby('u') if g['y'].nunique() == 2])
print('chosen-vs-not XGBoost: trees %d, test pooled AUC %.3f, per-user AUC %.3f' % (m.best_iteration + 1, roc_auc_score(yte, p), pu))
imp = pd.Series(m.get_booster().get_score(importance_type='total_gain'))
print((imp / imp.sum()).sort_values(ascending=False).round(3).head(6).to_string())
