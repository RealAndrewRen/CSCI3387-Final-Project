# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # Improving XGBoost, our best like model (Andrew)
# Milestone 2's XGBoost with the same rows, split and validation users, plus 18 features from the same information:
# the spread of the user's first 10 stars, their last 3 and their share of 1-2 stars, how long the history took and
# how long ago it ended, the year, the recipe's mean stars and their spread, its author's like rate and size, how old
# the recipe is, and co-raters (other users who liked, or disliked, the same history recipes).
#
# Recipe, author and co-rater numbers come from a pool that holds no target rating: Milestone 2's pool (every non-test
# user) minus the training targets. Leave-one-out on a pool that holds the targets, as Milestone 2 does for popularity,
# leaks the label once there are several such numbers: within a recipe, the lower its leave-one-out average, the higher
# the row's own rating. A first version did that and reached validation ROC AUC 0.84 but test 0.71.
#
# The settings were chosen on validation users by a random search over 20 settings (`src/exp_xgb.py`). Tuning alone,
# or the clean pool alone, changes little; the new features carry the gain. The model is refit on every training user
# with the validation-chosen number of trees and averaged over 5 seeds. All thresholds are chosen on validation users
# by macro F1.
#
# A last addition targets per-user ROC AUC, which compares recipes within one person. 37% of test ratings are of
# recipes that fewer than 5 pool users rated, and every rating-based number shrinks those toward one global average.
# A recipe's **content risk** replaces that average: a logistic regression on the recipe's step text, ingredients,
# tags and numbers, trained on the pool's ratings of *other* recipes (out-of-fold over recipes), predicts how often it
# disappoints; it is the prior of the recipe's observed dislike rate (empirical Bayes,
# $(\text{dislikes} + 20\,\text{prior}) / (\text{ratings} + 20)$). The penalty and the strength 20 were chosen on the
# pool in `src/exp_risk.py`, which also tested it with 5-fold cross-validation over training users. The recommender
# below uses the model with content risk as its preference term.

# %%
from xgboost import XGBClassifier
def user_auc(u, y, p):
    # mean per-user ROC AUC (rank-based)
    d = pd.DataFrame({'u': u, 'y': np.asarray(y, dtype=float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    d['rk_pos'] = d['rk'] * d['y']
    g = d.groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rpos=('rk_pos', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    nneg = g['n'] - g['npos']
    return float(((g['rpos'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * nneg)).mean())

xg_day = lambda s: (pd.to_datetime(pd.Series(np.asarray(s))) - pd.Timestamp('1999-01-01')).dt.days.values
xg_auth = pd.factorize(contributor)[0]
xg_sub = pd.read_csv(os.path.join(path, 'RAW_recipes.csv'), usecols=['id', 'submitted', 'steps', 'description']).set_index('id')
xg_sub = xg_sub.loc[recipes['id'].values]
xg_posted = xg_day(xg_sub['submitted'])
xg_tags = np.asarray(tags_01.sum(axis=1)).ravel()
g = history.groupby('u')
xg_hu = pd.DataFrame({'u_std': g['rating'].std(ddof=0), 'u_last3': g['rating'].apply(lambda s: s.values[-3:].mean()),
                      'u_frac_low': g['rating'].apply(lambda s: (s.values <= 2).mean())}).reindex(np.arange(n_users))
xg_hd = pd.DataFrame({'u': history['u'].values, 'd': xg_day(history['date'])}).groupby('u')['d'].agg(['min', 'max']).reindex(np.arange(n_users))

xg_pool = pop_ratings.drop(index=train.index)
pr, ps = xg_pool['r'].values, xg_pool['rating'].values.astype(float)
xg_cnt = np.bincount(pr, minlength=n_recipes).astype(float)
xg_s1, xg_s2 = np.bincount(pr, ps, minlength=n_recipes), np.bincount(pr, ps ** 2, minlength=n_recipes)
xg_like = np.bincount(pr, (xg_pool['y'].values == 1).astype(float), minlength=n_recipes)
xg_acnt = np.bincount(xg_auth[pr], minlength=xg_auth.max() + 1).astype(float)
xg_alike = np.bincount(xg_auth[pr], (xg_pool['y'].values == 1).astype(float), minlength=xg_auth.max() + 1)
xg_arec = np.bincount(xg_auth, minlength=xg_auth.max() + 1)
xg_gm, xg_prior = ps.mean(), (xg_pool['y'].values == 1).mean()
pu = pd.factorize(xg_pool['user_id'])[0]
L = sparse.csr_matrix(((xg_pool['y'].values == 1).astype(np.float32), (pu, pr)), shape=(pu.max() + 1, n_recipes))
D = sparse.csr_matrix(((xg_pool['y'].values == -1).astype(np.float32), (pu, pr)), shape=(pu.max() + 1, n_recipes))
A = sparse.csr_matrix((np.ones(len(pr), np.float32), (pu, pr)), shape=(pu.max() + 1, n_recipes))
xg_M_like, xg_M_dis = (H_like.astype(np.float32) @ L.T).tocsr(), (H_dislike.astype(np.float32) @ D.T).tocsr()
xg_LT, xg_AT = L.T.tocsr(), A.T.tocsr()

# content risk: the recipe's step text, ingredients, tags and numbers -> P(a rating of it is a dislike)
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
xg_steps = xg_sub['steps'].fillna('[]').map(lambda s: ' . '.join(ast.literal_eval(s)) if s.startswith('[') else s).str.lower()
xg_desc = xg_sub['description'].fillna('').str.lower()
xg_cues = {'vague': r"to taste|as needed|a pinch|a dash|handful|a can\b|1 can\b|a package|1 package|a jar\b",
           'precise': r"candy thermometer|soft ball|hard ball|hard crack|thermometer|temper\b|meringue|souffle|custard|caramel",
           'dough': r"\byeast\b|\bknead|\brise\b|punch down|proof",
           'until': r"\buntil\b", 'overnight': r"overnight|refrigerate|chill|freeze|marinate",
           'bake': r"\bbake|\boven\b|preheat", 'microwave': r"microwave", 'crockpot': r"crock ?pot|slow cooker"}
xg_dense = pd.DataFrame({'log_minutes': np.log1p(recipes['minutes'].clip(0, 10 ** 5).values), 'n_steps': recipes['n_steps'].values,
                         'n_ingredients': recipes['n_ingredients'].values, 'log_step_words': np.log1p(xg_steps.str.split().str.len().values),
                         'log_desc_words': np.log1p(xg_desc.str.split().str.len().fillna(0).values),
                         'year': pd.to_datetime(xg_sub['submitted']).dt.year.values})
for c, p in xg_cues.items():
    xg_dense['cue_' + c] = np.log1p(xg_steps.str.count(p).values)
xg_nut = np.log1p(np.clip(np.asarray(nutrition, dtype=float), 0, None))
for j in range(xg_nut.shape[1]):
    xg_dense['nut_%d' % j] = xg_nut[:, j]
xg_content = sparse.hstack([TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32).fit_transform(xg_steps.values),
                            sparse.csr_matrix(ingredients_tfidf), sparse.csr_matrix(tags_tfidf),
                            sparse.csr_matrix(StandardScaler().fit_transform(xg_dense.fillna(xg_dense.median()).values).astype(np.float32))]).tocsr()
xg_dis = np.bincount(pr, (xg_pool['y'].values == -1).astype(float), minlength=n_recipes)

def xg_fit_risk(idx):
    # one row per recipe and outcome, weighted by how many pool ratings had that outcome
    w = np.r_[xg_dis[idx], xg_cnt[idx] - xg_dis[idx]]
    keep = w > 0
    return LogisticRegression(C=0.03, solver='liblinear', max_iter=300).fit(
        xg_content[np.r_[idx, idx]][keep], np.r_[np.ones(len(idx)), np.zeros(len(idx))][keep], sample_weight=w[keep])

xg_rated, xg_unrated = np.flatnonzero(xg_cnt > 0), np.flatnonzero(xg_cnt == 0)
xg_risk_prior = np.zeros(n_recipes)
for a, b in KFold(5, shuffle=True, random_state=1).split(xg_rated):       # a recipe's prior never sees its own ratings
    xg_risk_prior[xg_rated[b]] = xg_fit_risk(xg_rated[a]).predict_proba(xg_content[xg_rated[b]])[:, 1]
xg_risk_prior[xg_unrated] = xg_fit_risk(xg_rated).predict_proba(xg_content[xg_unrated])[:, 1]
xg_dis_rate = (xg_pool['y'].values == -1).mean()
xg_risk_post = (xg_dis + 20 * xg_risk_prior) / (xg_cnt + 20)
xg_risk_post_g = (xg_dis + 20 * xg_dis_rate) / (xg_cnt + 20)
print('content risk: %d recipes with pool ratings, %d without' % (len(xg_rated), len(xg_unrated)))
del L, D, A, g, pu, pr, ps, xg_sub, xg_steps, xg_desc, xg_dense, xg_nut, xg_content

def xg_rowdot(M, B, u, r, chunk=40000):
    return np.concatenate([np.asarray(M[u[i:i + chunk]].multiply(B[r[i:i + chunk]]).sum(axis=1)).ravel() for i in range(0, len(u), chunk)])

def xg_features(df):
    u, r, t = df['u'].values, df['r'].values, xg_day(df['date'])
    X = pd.DataFrame({'u_std': xg_hu['u_std'].values[u], 'u_last3': xg_hu['u_last3'].values[u], 'u_frac_low': xg_hu['u_frac_low'].values[u]})
    X['u_hist_span'] = xg_hd['max'].values[u] - xg_hd['min'].values[u]
    X['t_since_hist'] = t - xg_hd['max'].values[u]
    X['t_position'] = df['rank'].values - k
    X['t_year'] = t / 365.25
    c = xg_cnt[r]
    X['pop_like_rate_clean'] = (xg_like[r] + 10 * xg_prior) / (c + 10)
    X['pop_log_count_clean'] = np.log1p(c)
    X['r_mean_stars'] = (xg_s1[r] + 5 * xg_gm) / (c + 5)
    X['r_std_stars'] = np.where(c > 1, np.sqrt(np.clip(xg_s2[r] / np.maximum(c, 1) - (xg_s1[r] / np.maximum(c, 1)) ** 2, 0, None)), np.nan)
    a = xg_auth[r]
    X['a_like_rate'] = (xg_alike[a] + 10 * xg_prior) / (xg_acnt[a] + 10)
    X['a_log_ratings'], X['a_log_recipes'] = np.log1p(xg_acnt[a]), np.log1p(xg_arec[a])
    X['r_age_days'], X['r_n_tags'] = t - xg_posted[r], xg_tags[r]
    cl_, cr_ = xg_rowdot(xg_M_like, xg_LT, u, r), xg_rowdot(xg_M_like, xg_AT, u, r)
    X['cf_like_rate'], X['cf_log_n'] = (cl_ + 10 * xg_prior) / (cr_ + 10), np.log1p(cr_)
    dl_, dr_ = xg_rowdot(xg_M_dis, xg_LT, u, r), xg_rowdot(xg_M_dis, xg_AT, u, r)
    X['cfd_like_rate'], X['cfd_log_n'] = (dl_ + 10 * xg_prior) / (dr_ + 10), np.log1p(dr_)
    X['risk_prior'], X['risk_post'] = xg_risk_prior[r], xg_risk_post[r]
    X['risk_post_minus_global'] = xg_risk_post[r] - xg_risk_post_g[r]
    return X.astype(np.float32)

xg_new_tr, xg_new_te = xg_features(train), xg_features(test)
xg_clean = ['pop_like_rate_clean', 'pop_log_count_clean']
xg_risk = ['risk_prior', 'risk_post', 'risk_post_minus_global']
xg_cols18 = ([c for c in feature_cols if c not in ('pop_like_rate', 'pop_log_count')] + xg_clean +
             [c for c in xg_new_tr.columns if c not in xg_clean + xg_risk])
xg_cols = xg_cols18 + xg_risk                                            # the model the recommender uses
XG_tr = pd.concat([X_train_df[feature_cols].reset_index(drop=True), xg_new_tr], axis=1)[xg_cols]
XG_te = pd.concat([X_test_df[feature_cols].reset_index(drop=True), xg_new_te], axis=1)[xg_cols]
del xg_new_tr, xg_new_te
print('features: %d with content risk, %d without (Milestone 2: %d)' % (len(xg_cols), len(xg_cols18), len(feature_cols)))

# %%
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score
xg_params = dict(tree_method='hist', learning_rate=0.1, max_depth=4, min_child_weight=20.0, subsample=0.7,
                 colsample_bytree=0.5, reg_lambda=30.0, reg_alpha=0.0)
xg_ytr, xg_yte = (train['y'].values == 1).astype(int), (test['y'].values == 1).astype(int)

def xg_fit(cols):
    # trees chosen on validation users; then refit on every training user with 5 seeds, averaged
    vm = XGBClassifier(n_estimators=3000, random_state=67, eval_metric='auc', early_stopping_rounds=100, **xg_params)
    vm.fit(XG_tr.iloc[fit_idx][cols], xg_ytr[fit_idx], eval_set=[(XG_tr.iloc[val_idx][cols], xg_ytr[val_idx])], verbose=False)
    nt = vm.best_iteration + 1
    vp = vm.predict_proba(XG_tr.iloc[val_idx][cols], iteration_range=(0, nt))[:, 1]
    ms = [XGBClassifier(n_estimators=nt, random_state=s, **xg_params).fit(XG_tr[cols], xg_ytr) for s in [67, 1, 2, 3, 4]]
    return vm, nt, vp, ms, np.mean([m.predict_proba(XG_te[cols])[:, 1] for m in ms], axis=0)

_, xg_trees18, xg_val_prob18, _, xg_test_prob18 = xg_fit(xg_cols18)
xg_val_model, xg_trees, xg_val_prob, xg_models, xg_test_prob = xg_fit(xg_cols)

def xg_threshold(vp):
    ths = np.linspace(0.3, 0.97, 68)
    return ths[int(np.argmax([f1_score(xg_ytr[val_idx], vp >= t, average='macro') for t in ths]))]

xg_rows = []
for name, vp, tp in [('XGBoost (Milestone 2)', val_prob, test_prob), ('XGBoost, improved', xg_val_prob18, xg_test_prob18),
                     ('XGBoost, improved + content risk', xg_val_prob, xg_test_prob)]:
    th = xg_threshold(vp)
    xg_rows.append({'model': name, 'ROC AUC': roc_auc_score(xg_yte, tp), 'per-user ROC AUC': user_auc(test['u'].values, xg_yte, tp),
                    'disliked AP': average_precision_score(1 - xg_yte, 1 - tp), 'threshold': th,
                    'macro F1': f1_score(xg_yte, tp >= th, average='macro'), 'balanced accuracy': balanced_accuracy_score(xg_yte, tp >= th)})

def xg_user_aucs(p):
    # per-user ROC AUC of every test user with both a like and a dislike
    d = pd.DataFrame({'u': test['u'].values, 'y': xg_yte.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))

xg_users = np.unique(test['u'].values)
xg_pos = pd.Series(np.arange(len(test))).groupby(test['u'].values).apply(np.array).reindex(xg_users).values
xg_du = (xg_user_aucs(xg_test_prob) - xg_user_aucs(xg_test_prob18)).reindex(xg_users).values
rng = np.random.default_rng(0)
xg_boot, xg_boot_risk = [], []
for _ in range(500):
    s = rng.integers(0, len(xg_users), len(xg_users))
    idx = np.concatenate(xg_pos[s])
    xg_boot.append(roc_auc_score(xg_yte[idx], xg_test_prob18[idx]) - roc_auc_score(xg_yte[idx], test_prob[idx]))
    xg_boot_risk.append(np.nanmean(xg_du[s]))
print('%d trees; improved minus Milestone 2, test ROC AUC: %+.4f (95%% interval %+.4f to %+.4f)' % (
    xg_trees18, xg_rows[1]['ROC AUC'] - xg_rows[0]['ROC AUC'], np.percentile(xg_boot, 2.5), np.percentile(xg_boot, 97.5)))
print('%d trees; content risk added, per-user ROC AUC: %+.4f (95%% interval %+.4f to %+.4f)' % (
    xg_trees, np.nanmean(xg_du), np.percentile(xg_boot_risk, 2.5), np.percentile(xg_boot_risk, 97.5)))
xg_gain = pd.Series(xg_val_model.get_booster().get_score(importance_type='gain')).reindex(xg_cols).fillna(0)
print('largest shares of gain:', ', '.join('%s %.2f' % kv for kv in (xg_gain / xg_gain.sum()).sort_values(ascending=False).head(8).items()))
pd.DataFrame(xg_rows).set_index('model').round(4)
