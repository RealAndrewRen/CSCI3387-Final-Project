# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# ## How much data is needed, and why a binary label? (Andrew; Milestone 2 feedback)
# The feedback asked how we would know that the full dataset is not needed, and why we predict liked versus disliked
# rather than the stars.
# 1. **Learning curve.** The like model (Milestone 2's XGBoost, same settings and features) is refit on a random 2% to
#    100% of the fitting users (three random draws below 100%) and scored on the same test users. Validation and test
#    users never change. The same curve for the choice model takes much longer; it is a development script
#    (`src/exp_learning_curve.py`), and the report gives its results.
# 2. **Stars.** An XGBoost regressor predicts the 1-5 stars from the same features. We compare its error with the
#    user's mean rating, and check how well its predicted stars rank liked recipes above disliked ones.
#
# (These cells come before the preference section, which frees memory by dropping the Milestone 2 feature tables.)

# %%
from xgboost import XGBClassifier, XGBRegressor

def user_auc(u, y, p):
    # mean per-user ROC AUC (rank-based)
    d = pd.DataFrame({'u': u, 'y': np.asarray(y, dtype=float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    d['rk_pos'] = d['rk'] * d['y']
    g = d.groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rpos=('rk_pos', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    nneg = g['n'] - g['npos']
    return float(((g['rpos'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * nneg)).mean())

m2_params = dict(n_estimators=1000, learning_rate=0.1, max_depth=5, reg_lambda=10.0, early_stopping_rounds=50,
                 tree_method='hist', random_state=67)
lc_yf = train['y'].values[fit_idx] == 1
lc_yv = train['y'].values[val_idx] == 1
lc_yt = test['y'].values == 1
lc_uf, lc_ut = train['u'].values[fit_idx], test['u'].values
lc_fit_users = np.unique(lc_uf)
lc_rows = []
for lc_frac in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
    for lc_seed in ([0, 1, 2] if lc_frac < 1 else [0]):
        lc_keep = np.random.default_rng(lc_seed).choice(lc_fit_users, max(1, round(lc_frac * len(lc_fit_users))), replace=False)
        lc_k = np.isin(lc_uf, lc_keep)
        lc_m = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **m2_params).fit(
            X_fit[lc_k], lc_yf[lc_k], eval_set=[(X_val, lc_yv)], verbose=False)
        lc_p = lc_m.predict_proba(X_test)[:, 1]
        lc_rows.append({'share of fitting users': lc_frac, 'seed': lc_seed, 'users': len(lc_keep), 'rows': int(lc_k.sum()),
                        'ROC AUC': roc_auc_score(lc_yt, lc_p), 'per-user ROC AUC': user_auc(lc_ut, lc_yt, lc_p)})
learning_curve = pd.DataFrame(lc_rows)
learning_curve.groupby('share of fitting users')[['users', 'ROC AUC', 'per-user ROC AUC']].agg(['mean', 'std']).round(3)

# %%
# stars instead of liked / disliked
stars_fit = train['rating'].values[fit_idx].astype(float)
stars_val = train['rating'].values[val_idx].astype(float)
stars_test = test['rating'].values.astype(float)
star_model = XGBRegressor(objective='reg:squarederror', eval_metric='rmse', **m2_params).fit(
    X_fit, stars_fit, eval_set=[(X_val, stars_val)], verbose=False)
star_pred = np.clip(star_model.predict(X_test), 1, 5)
like_model_full = XGBClassifier(objective='binary:logistic', eval_metric='logloss', **m2_params).fit(
    X_fit, lc_yf, eval_set=[(X_val, lc_yv)], verbose=False)
like_pred = like_model_full.predict_proba(X_test)[:, 1]
rmse = lambda a: float(np.sqrt(np.mean((a - stars_test) ** 2)))
pd.Series({'RMSE, XGBoost regressor': rmse(star_pred),
           'RMSE, user mean rating': rmse(X_test['u_mean_rating'].values),
           'RMSE, overall mean': rmse(np.full(len(stars_test), stars_fit.mean())),
           'ROC AUC liked, from predicted stars': roc_auc_score(lc_yt, star_pred),
           'per-user ROC AUC liked, from predicted stars': user_auc(lc_ut, lc_yt, star_pred),
           'ROC AUC liked, classifier': roc_auc_score(lc_yt, like_pred),
           'per-user ROC AUC liked, classifier': user_auc(lc_ut, lc_yt, like_pred),
           'share of test ratings that are 5 stars': float(np.mean(stars_test == 5)),
           'share of test ratings that are 4 stars': float(np.mean(stars_test == 4))}).round(3)
