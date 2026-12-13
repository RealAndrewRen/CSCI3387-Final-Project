# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # What Limits Performance (Andrew)
#
# Every liked-vs-disliked model in this notebook lands in the same place: pooled ROC AUC near 0.74-0.75 and
# per-user ROC AUC near 0.61, no matter the model (XGBoost, M4, factorization), the features or the extra data.
# This section measures *why*, with five tests, mostly on the Food.com split (same test users and target ratings as
# Milestone 2):
#
# 1. **An upper bound.** Give a "model" information no real model has: each test user's like rate on their *other*
#    hidden ratings. If even that cannot reach 0.8, the target is above what person-level information allows.
# 2. **Everything known before the meal.** Before each target, let the model know all of the user's earlier
#    ratings (not only the first 10), the date, the recipe's popularity before that date, and the author.
# 3. **What is known after the meal.** A "taster" model reads the review the user wrote *after* cooking and predicts
#    liked vs disliked.
# 4. **More labels.** The taster rates 44,000 reviews that have no stars; do those extra labels help? A
#    self-training control (the model labels extra rows itself) separates new information from more rows.
# 5. **More low ratings.** Only 6% of Food.com ratings are below 4. Is the model better for users who give more low
#    ratings, and on MovieLens-1M, where 42% of ratings are below 4?

# %%
# free memory
import gc
for name in ['review_vec', 'S_fc', 'light_users', 'small_users', 'bpr_score', 'f_bpr', 'f_recent', 'H3', 'p3_ing', 'p3_tag',
             'month_counts', 'season', 'pool_fc', 'h_fc', 'mf_res']:
    globals().pop(name, None)
gc.collect()

# %%
# 1. upper bound: leave-one-out like rate
import gc
from scipy.stats import rankdata
liked_test = (test['y'].values == 1).astype(float)
g_test = pd.Series(liked_test).groupby(test['u'].values)
oracle_rate = ((g_test.transform('sum') - liked_test) / (g_test.transform('size') - 1)).values
ok = np.isfinite(oracle_rate)
limits = {}
limits['XGBoost, first 10 ratings (Milestone 2)'] = ('first 10 ratings', roc_auc_score(liked_test[ok], test_prob[ok]))
limits['oracle: user\'s like rate on their other hidden ratings'] = (
    'the answers for the user\'s other test recipes', roc_auc_score(liked_test[ok], oracle_rate[ok]))
limits['oracle + XGBoost (rank average)'] = (
    'both', roc_auc_score(liked_test[ok], rankdata(oracle_rate[ok]) + rankdata(test_prob[ok])))
print('test ratings that are likes: %.1f%%' % (100 * liked_test.mean()))
pd.DataFrame(limits, index=['knows', 'pooled ROC AUC']).T.round(3)

# %% include choice_lab.py

# %%
# 2. everything known before the meal
submitted = pd.read_csv(os.path.join(path, 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
recipe_posted_day = to_day(submitted.loc[recipes['id'].values, 'submitted'].values)
del submitted
C_fc = build_context(pref_fc, S_app, pool_plus, authors=contributor, available_day=recipe_posted_day)
T_roll = targets(C_fc)
te_roll, va_roll = S_app['is_test'][T_roll['u'].values], S_app['is_val'][T_roll['u'].values]
m2_feats = pd.concat([X_train_df, X_test_df], ignore_index=True).drop(columns=['user', 'y']).add_prefix('m2_')
m2_keys = pd.concat([train[['u', 'r']], test[['u', 'r']]], ignore_index=True)
m2_feats['u'], m2_feats['item'] = m2_keys['u'].values, m2_keys['r'].values
m2_feats = m2_feats.drop_duplicates(['u', 'item'])
X_roll = pd.concat([T_roll[['u', 'item']].merge(m2_feats, on=['u', 'item'], how='left').drop(columns=['u', 'item']),
                    choice_features(C_fc, T_roll['u'].values, T_roll['rank'].values, T_roll['day'].values, T_roll['item'].values)],
                   axis=1)
del m2_feats, m2_keys
roll_like = XGBClassifier(objective='binary:logistic', **dict(XGB, eval_metric='auc'))
roll_like.fit(X_roll[~te_roll & ~va_roll], T_roll['y'].values[~te_roll & ~va_roll],
              eval_set=[(X_roll[~te_roll & va_roll], T_roll['y'].values[~te_roll & va_roll])], verbose=False)
p_roll = roll_like.predict_proba(X_roll[te_roll])[:, 1]
limits['rolling: all earlier ratings, the date, authors (+ M2 features)'] = (
    'everything before the meal', roc_auc_score(T_roll['y'].values[te_roll], p_roll))
roll_per_user = user_auc(T_roll['u'].values[te_roll], T_roll['y'].values[te_roll], p_roll)
print('rolling model: pooled ROC AUC %.3f, per-user ROC AUC %.3f (%d features)' % (
    limits['rolling: all earlier ratings, the date, authors (+ M2 features)'][1], roll_per_user, X_roll.shape[1]))
del X_roll

# %%
# 3. the taster: TF-IDF + logistic regression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
rev = pd.read_csv(os.path.join(path, 'RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'date', 'rating', 'review'])
rev = rev[rev['recipe_id'].isin(recipe_row.index)]
rev['review'] = rev['review'].fillna('')
test_user_ids = set(users[is_test])
starred = rev[rev['rating'] > 0]
taster_train = starred[~starred['user_id'].isin(test_user_ids)].sample(400000, random_state=0)
taster_check = starred[starred['user_id'].isin(test_user_ids)]
taster_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200000, sublinear_tf=True)
Xt = taster_vec.fit_transform(taster_train['review'])
taster = LogisticRegression(C=4.0, max_iter=2000, solver='liblinear')
taster.fit(Xt, (taster_train['rating'] >= 4).astype(int))
taster_auc = roc_auc_score(taster_check['rating'] >= 4, taster.predict_proba(taster_vec.transform(taster_check['review']))[:, 1])
limits['taster: reads the review written after cooking'] = ('the review (after the meal)', taster_auc)
taster_thr = np.quantile(taster.predict_proba(Xt)[:, 1], 1 - (taster_train['rating'] >= 4).mean())
taster_words = np.array(taster_vec.get_feature_names_out())
order_w = np.argsort(taster.coef_[0])
print('taster ROC AUC on test users\' starred reviews: %.3f' % taster_auc)
print('words that mean "disliked": ' + ', '.join(taster_words[order_w[:15]]))
print('words that mean "liked":    ' + ', '.join(taster_words[order_w[::-1][:15]]))
del Xt, taster_train, taster_check, starred

# %%
# 4. more labels from the taster
unrated = rev[(rev['rating'] == 0) & rev['review'].str.strip().ne('') & ~rev['user_id'].isin(test_user_ids)].copy()
unrated['p_like'] = taster.predict_proba(taster_vec.transform(unrated['review']))[:, 1]
del rev
taster_rated = pd.DataFrame({'user': unrated['user_id'].values, 'item': recipe_row[unrated['recipe_id']].values,
                             'rating': np.where(unrated['p_like'] >= taster_thr, 5.0, 2.0), 'date': unrated['date'].values,
                             'p_like': unrated['p_like'].values})
print('starless reviews rated: %d; the taster calls %.1f%% of them disliked (starred reviews: %.1f%% disliked)' % (
    len(unrated), 100 * (taster_rated['rating'] < 4).mean(), 100 * (R_fc['rating'] <= 3).mean()))
del unrated

def like_run(pool, extra=None):
    S_ = make_split(pref_fc, 10, 11, 10, 60, pool_ratings=pool)
    T_ = S_['targ']; te_ = S_['is_test'][T_['u'].values]; va_ = S_['is_val'][T_['u'].values]
    X_ = pair_features(S_, T_['u'].values, T_['item'].values, use_reviews=False)
    Xtr, ytr, vtr = X_[~te_], T_['y'].values[~te_].astype(float), va_[~te_]
    if extra is not None:
        Xtr = pd.concat([Xtr, pair_features(S_, extra['u'].values, extra['item'].values, use_reviews=False)], ignore_index=True)
        ytr, vtr = np.r_[ytr, extra['label'].values], np.r_[vtr, S_['is_val'][extra['u'].values]]
    m = XGBRegressor(objective='reg:logistic', **XGB)
    m.fit(Xtr[~vtr], ytr[~vtr], eval_set=[(Xtr[vtr], ytr[vtr])], verbose=False)
    p = m.predict(X_[te_])
    return {'pooled ROC AUC': roc_auc_score(T_['y'].values[te_], p),
            'per-user ROC AUC': user_auc(T_['u'].values[te_], T_['y'].values[te_], p),
            'extra training rows': 0 if extra is None else len(extra)}, S_, m

from xgboost import XGBRegressor
aug = {}
aug['baseline (Food.com + HUMMUS interactions)'], S_aug, teacher = like_run(pool_plus)
uidx_aug = pd.Series(np.arange(S_aug['n_u']), index=np.sort(S_aug['hist']['user'].unique()))
own = taster_rated[taster_rated['user'].isin(uidx_aug.index)].copy()
own['u'] = uidx_aug[own['user']].values
own = own[~S_aug['is_test'][own['u'].values]].rename(columns={'p_like': 'label'})
pool_taster = pd.concat([pool_plus, taster_rated.drop(columns='p_like')], ignore_index=True)
aug['+ taster-rated reviews (counts and soft-labeled rows)'], _, _ = like_run(pool_taster, extra=own[['u', 'item', 'label']])
su, sr = sample_negatives(S_aug, np.repeat(np.flatnonzero(~S_aug['is_test']), 3), 1, np.random.default_rng(3), 'popular')
self_rows = pd.DataFrame({'u': su, 'item': sr, 'label': teacher.predict(pair_features(S_aug, su, sr, use_reviews=False))})
aug['control: self-training (model labels its own extra rows)'], _, _ = like_run(pool_plus, extra=self_rows)
del S_aug, pool_taster, self_rows, own
gc.collect()
aug_table = pd.DataFrame(aug).T.round(3)
aug_table

# %%
# 5. more low ratings: picky users and MovieLens
def picky_rows(S, name):
    T = S['targ']; u = T['u'].values; y = T['y'].values
    te, va = S['is_test'][u], S['is_val'][u]
    X = pair_features(S, u, T['item'].values, use_reviews=False)
    p_all = fit_xgb(X[~te], y[~te], va[~te]).predict_proba(X[te])[:, 1]
    ndis = S['u_ndis'][u]
    trp = ~te & (ndis >= 3)
    p_picky = fit_xgb(X[trp], y[trp], va[trp]).predict_proba(X[te])[:, 1]
    pop, ut, yt, nt = X['pop_like_rate'].values[te], u[te], y[te], ndis[te]
    rows = []
    for g, m in [('all test users', np.ones(len(ut), bool)), ('0 dislikes in first 10', nt == 0),
                 ('1-2 dislikes in first 10', (nt >= 1) & (nt <= 2)), ('3+ dislikes in first 10 (picky)', nt >= 3)]:
        rows.append({'dataset': name, 'test users': g, 'users': len(np.unique(ut[m])), 'targets below 4': 1 - yt[m].mean(),
                     'pooled ROC AUC': roc_auc_score(yt[m], p_all[m]), 'per-user ROC AUC': user_auc(ut[m], yt[m], p_all[m]),
                     'per-user, popularity alone': user_auc(ut[m], yt[m], pop[m]),
                     'per-user, trained on picky users only': user_auc(ut[m], yt[m], p_picky[m]) if g.endswith('(picky)') else np.nan})
    return rows

ml_data = movielens_1m()
S_ml = make_split(ml_data, 10, 11, 10, 60, max_users=3000)
print('ratings below 4: Food.com %.1f%%, Allrecipes %.1f%%, MovieLens-1M %.1f%%' % (
    100 * (R_fc['rating'] < 4).mean(), 100 * (pref_ar['ratings']['rating'] < 4).mean(), 100 * (ml_data['ratings']['rating'] < 4).mean()))
picky_table = pd.DataFrame(picky_rows(S_app, 'Food.com') + picky_rows(S_ar, 'Allrecipes') + picky_rows(S_ml, 'MovieLens-1M'))
del S_ml, ml_data
gc.collect()
picky_table.set_index(['dataset', 'test users']).round(3)

# %%
limits_table = pd.DataFrame(limits, index=['knows', 'pooled ROC AUC']).T
limits_table['pooled ROC AUC'] = limits_table['pooled ROC AUC'].astype(float).round(3)
limits_table

# %% [markdown]
# **Reading the results.** Knowing each user's like rate on their other hidden ratings (impossible in practice)
# does not get far past 0.75 on its own, and knowing everything before the meal does not reach 0.8. The taster,
# reading what the user wrote after cooking, is far more accurate: the information that separates a liked recipe
# from a disliked one mostly appears after the meal ("bland", "too salty", "sorry"). Extra labels from the taster
# change little, about as much as the self-training control, so the limit is not the number of labels. More low
# ratings do not help either: for picky users, and on MovieLens with 42% low ratings, the model orders one person's
# items barely better than popularity. Before the meal (or the movie), ratings of things people chose to try are
# explained mostly by how generous the person is and how good the item is; personal taste adds little. The useful
# signal is in *what they choose*, which the next section models directly.
