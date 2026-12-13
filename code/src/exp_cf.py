# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Collaborative signal: among other users who liked (or disliked) the recipes in my first 10 ratings and also
# rated the candidate, what share liked the candidate? Uses only non-test users' ratings; a user's own ratings
# never count toward their own feature (no leakage).
import numpy as np, pandas as pd, time
from scipy import sparse
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from dev_env import load_env
ns = load_env()
pop, users, n_users, n_recipes = ns['pop_ratings'], ns['users'], ns['n_users'], ns['n_recipes']
rater_ids = np.unique(pop['user_id'])
rj = pd.Series(np.arange(len(rater_ids)), index=rater_ids)
j = rj[pop['user_id']].values
L = sparse.csr_matrix(((pop['y'] == 1).astype(float), (j, pop['r'])), shape=(len(rater_ids), n_recipes))
A = sparse.csr_matrix((np.ones(len(pop)), (j, pop['r'])), shape=(len(rater_ids), n_recipes))
Lc, Ac = L.tocsc(), A.tocsc()
self_j = pd.Series(users).map(rj).values          # rater column of each of our users (NaN for test users)

def co_matrix(H):
    M = (H @ L.T).tocsr().tolil()                 # M[u, j]: how many of u's history recipes (in H) rater j liked
    for u in np.flatnonzero(~np.isnan(self_j)):
        M[u, int(self_j[u])] = 0                  # never count the user themself
    return M.tocsr()

t = time.time()
M_like, M_dis = co_matrix(ns['H_like']), co_matrix(ns['H_dislike'])
print('co-rater matrices in %.0fs' % (time.time() - t), flush=True)

def cf_features(df):
    u, r = df['u'].values, df['r'].values
    out = {}
    for name, M in [('like', M_like), ('dis', M_dis)]:
        Mu = M[u]
        liked = np.asarray(Mu.multiply(Lc[:, r].T).sum(axis=1)).ravel()
        rated = np.asarray(Mu.multiply(Ac[:, r].T).sum(axis=1)).ravel()
        out['cf_%s_rate' % name] = (liked + 10 * 0.93) / (rated + 10)     # smoothed toward the overall like rate
        out['cf_%s_n' % name] = np.log1p(rated)
    return pd.DataFrame(out)

t = time.time()
cf_tr, cf_te = cf_features(ns['train']), cf_features(ns['test'])
print('features in %.0fs; test examples with any co-rater: %.1f%% (via liked history), %.1f%% (via disliked history)' % (
    time.time() - t, 100 * (cf_te['cf_like_n'] > 0).mean(), 100 * (cf_te['cf_dis_n'] > 0).mean()), flush=True)

tr, te, cols = ns['X_train_df'], ns['X_test_df'], ns['feature_cols']
fit_idx, val_idx = ns['fit_idx'], ns['val_idx']
def per_user_auc(df, p):
    d = pd.DataFrame({'u': df['user'].values, 'y': df['y'].values == 1, 'p': p})
    return np.mean([roc_auc_score(g['y'], g['p']) for _, g in d.groupby('u') if g['y'].nunique() == 2])

for name, Xtr, Xte in [('baseline features', tr[cols], te[cols]),
                       ('+ collaborative features', pd.concat([tr[cols].reset_index(drop=True), cf_tr], axis=1),
                        pd.concat([te[cols].reset_index(drop=True), cf_te], axis=1))]:
    m = XGBClassifier(objective='binary:logistic', n_estimators=1000, learning_rate=0.1, max_depth=5, reg_lambda=10.0,
                      tree_method='hist', random_state=67, early_stopping_rounds=50, eval_metric='logloss')
    y = (tr['y'] == 1).astype(int).values
    m.fit(Xtr.iloc[fit_idx], y[fit_idx], eval_set=[(Xtr.iloc[val_idx], y[val_idx])], verbose=False)
    p = m.predict_proba(Xte)[:, 1]
    print('%-26s trees %4d   test pooled AUC %.3f   per-user AUC %.3f' % (name, m.best_iteration + 1, roc_auc_score(te['y'] == 1, p), per_user_auc(te, p)), flush=True)

# per-user AUC of each single feature (direction-free) on test
te2 = pd.concat([te.reset_index(drop=True), cf_te], axis=1)
d = te2.assign(liked=te2['y'] == 1)
groups = [g for _, g in d.groupby('user') if g['liked'].nunique() == 2]
res = {}
for c in cols + list(cf_te.columns):
    a = np.mean([roc_auc_score(g['liked'], g[c]) if g[c].nunique() > 1 else 0.5 for g in groups])
    res[c] = max(a, 1 - a)
print(pd.Series(res).sort_values(ascending=False).round(3).head(12).to_string())
