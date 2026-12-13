# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # Improving the Preference Term (Andrew)
#
# The recommender ranks recipes for **one** user at a time, so what matters is how well a model orders one
# person's recipes (per-user ROC AUC), not the pooled ROC AUC. Within one user, Armand's XGBoost (0.637
# per-user) is barely better than ranking by popularity alone (0.625), and every personalization feature is
# near 0.51 on its own: users give 4-5 stars to 93% of what they cook, so there is little taste to learn from
# liked-vs-disliked. This section tries three things:
#
# 1. **A "would they cook it?" model**: recipes a user rated (any stars) against recipes they never rated.
#    It is scored the standard way for recommenders: each hidden recipe is ranked against 99 recipes the user
#    never rated (HR@10 = share in the top 10, NDCG@10 rewards higher places).
# 2. **More taste evidence**: longer histories (first 5, 10 or 20 ratings, same users and same targets) and
#    features from the review text users wrote on their history recipes.
# 3. **A second dataset and other methods**: Allrecipes ratings (Gao et al. 2020), and matrix factorization
#    (BPR) with and without ingredient embeddings.
#
# Popularity and co-rater counts here come only from users who are not in the training or test sets, so no
# example ever sees its own rating. Food.com uses the same users, train/test split and target ratings as above.

# %%
# free memory
import gc
for name in ['lm', 'top_blocks', 'yes_no_head', 'optimizer', 'params', 'best_state', 'tok', 'ft_train', 'ex',
             'raw_recipes', 'pp_recipes', 'tag_lists', 'recipe_ingr_text', 'history_text', 'raw_ingredients',
             'raw_unique', 'raw_index', 'raw_01', 'train_data', 'test_data', 'X', 'X_fit', 'X_val', 'check_log',
             'xg_M_like', 'xg_M_dis', 'xg_LT', 'xg_AT', 'XG_tr', 'XG_te', 'xg_models', 'xg_val_model']:
    globals().pop(name, None)
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# %% include pref_data.py

# %% include pref_lab.py

# %%
# Food.com, history = first 10 ratings
pref_fc, review_vec = foodcom(globals())
pref_res = {}
pref_res['Food.com'], S_fc = run_experiment(pref_fc, 10, 11, 10, 60, review_vec=review_vec, label='Food.com', diagnostics=True)

# %%
# per-user ROC AUC of single features
diag = pd.DataFrame({'liked vs disliked': pref_res['Food.com']['diag_like'],
                     'chose vs did not (popularity-matched)': pref_res['Food.com']['diag_cook_popular']})
diag.sort_values('chose vs did not (popularity-matched)', ascending=False).head(12).round(3)

# %%
# without review or time features
pref_res['Food.com, no reviews'], _ = run_experiment(pref_fc, 10, 11, 10, 60, label='Food.com, no reviews',
                                                     use_reviews=False, S=S_fc)
pref_res['Food.com, no reviews or time'], _ = run_experiment(pref_fc, 10, 11, 10, 60, label='Food.com, no reviews or time',
                                                             use_reviews=False, S=S_fc,
                                                             drop_cols=['days_recipe_existed', 'pop_era_log_count'])

# %%
# Allrecipes (10,000 users)
pref_ar = allrecipes()
pref_res['Allrecipes'], S_ar = run_experiment(pref_ar, 10, 11, 10, 60, label='Allrecipes', diagnostics=True, max_users=10000)

# %%
# matrix factorization (BPR)
mf_res = {}
for name, data, S in [('Food.com', pref_fc, S_fc), ('Allrecipes', pref_ar, S_ar)]:
    for hybrid in [False, True]:
        mf_res[(name, hybrid)] = run_bpr(data, S, hybrid=hybrid, verbose=False)

# %%
# summary: would they cook it?
rows = []
for name in ['Food.com', 'Allrecipes']:
    r = pref_res[name]
    rows.append({'dataset': name, 'method': 'popularity', 'HR@10': r['pop_hr10_uniform'], 'HR@10, popularity-matched': r['pop_hr10_popular']})
    rows.append({'dataset': name, 'method': 'like model (liked vs disliked)', 'HR@10': r['like_model_hr10_uniform'],
                 'HR@10, popularity-matched': r['like_model_hr10_popular']})
    for hybrid in [False, True]:
        m = mf_res[(name, hybrid)]
        rows.append({'dataset': name, 'method': m['method'], 'HR@10': m['hr10_uniform'], 'HR@10, popularity-matched': m['hr10_popular']})
    rows.append({'dataset': name, 'method': 'cook model (XGBoost)', 'HR@10': r['cook_hr10_uniform'], 'HR@10, popularity-matched': r['cook_hr10_popular']})
cook_table = pd.DataFrame(rows).set_index(['dataset', 'method']).round(3)
cook_table

# %%
# liked vs disliked, and cooked AND liked
rows = []
for name in ['Food.com', 'Food.com, no reviews', 'Food.com, no reviews or time', 'Allrecipes']:
    r = pref_res[name]
    rows.append({'run': name, 'cook: HR@10': r['cook_hr10_uniform'], 'cook: HR@10 popularity-matched': r['cook_hr10_popular'],
                 'like: pooled AUC': r['like_pooled_auc'], 'like: per-user AUC': r['like_per_user_auc'],
                 'popularity: per-user AUC': r['like_per_user_auc_popularity'],
                 'liked HR@10: popularity': r['liked_hr10_popularity'], 'liked HR@10: cook': r['liked_hr10_cook'],
                 'liked HR@10: like': r['liked_hr10_like'], 'liked HR@10: cook x like': r['liked_hr10_cook_x_like']})
pd.DataFrame(rows).set_index('run').round(3)

# %%
# history length: 5, 10 or 20 ratings
hist_res = {}
for name, data, rv in [('Food.com', pref_fc, review_vec), ('Allrecipes', pref_ar, None)]:
    for k_hist in [5, 10, 20]:
        hist_res[(name, k_hist)], _ = run_experiment(data, k_hist, 21, 20, 50, review_vec=rv, verbose=False, max_users=4000)
hist_table = pd.DataFrame([{'dataset': n, 'history': kh, 'like: per-user AUC': r['like_per_user_auc'],
                            'cook: HR@10': r['cook_hr10_uniform'], 'cook: HR@10 popularity-matched': r['cook_hr10_popular'],
                            'liked HR@10: cook x like': r['liked_hr10_cook_x_like']}
                           for (n, kh), r in hist_res.items()]).set_index(['dataset', 'history']).round(3)
hist_table

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for name, color in [('Food.com', '#2a78d6'), ('Allrecipes', '#eb6834')]:
    t = hist_table.loc[name]
    ax[0].plot(t.index, t['like: per-user AUC'], 'o-', lw=1.6, ms=6, c=color, label=name)
    ax[1].plot(t.index, t['cook: HR@10'], 'o-', lw=1.6, ms=6, c=color, label=name)
ax[0].set_title('liked vs disliked: per-user ROC AUC')
ax[1].set_title('would they cook it: HR@10 (99 random negatives)')
for a in ax:
    a.set_xlabel('history length (first k ratings)')
    a.set_xticks([5, 10, 20])
    a.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The recommender with the new preference term
# The preference term becomes P(cook) x P(like): the cook model above times Armand's like model. We repeat
# the ground-truth test from the recommender section (same users, pantries and limits) and also report how
# often the recipe the user really cooked lands in the top 5 of its request.

# %%
ml_fc, mc_fc = S_fc['models']

def preference(u, r):
    p_like = final_model.predict_proba(make_features(pd.DataFrame({'u': np.full(len(r), u), 'r': r, 'y': 0}),
                                                     leave_one_out=False)[feature_cols])[:, 1]
    p_cook = mc_fc.predict_proba(pair_features(S_fc, np.full(len(r), u), r))[:, 1]
    return p_cook * p_like

gt_rng = np.random.default_rng(3)
gt_rows2 = []
for u in gt_rng.choice(both[both].index.values, n_gt_users, replace=False):
    ex_u = test[test['u'] == u]
    for label, pool in [('liked', ex_u[ex_u['y'] == 1]), ('disliked', ex_u[ex_u['y'] == -1])]:
        r = pool['r'].values[gt_rng.integers(len(pool))]
        own = [j for j in recipe_cols[r] if not is_staple[j]]
        if len(own) < 4:
            continue
        drop = set(gt_rng.choice(own, 2, replace=False))
        pantry = {col_name[j]: None for j in own if j not in drop}
        res = rank_recipes(u, pantry, budget=col_price[list(drop)].sum() + 0.01, max_minutes=recipe_minutes[r], w_like=1.0)
        pos = np.flatnonzero(res['recipes'] == r) if res['feasible'] else []
        gt_rows2.append({'u': u, 'label': label, 'rank': pos[0] + 1 if len(pos) else np.nan})
gt2 = pd.DataFrame(gt_rows2).dropna()
compare = pd.DataFrame({
    'pantry only (w_like = 0)': gt[gt['w_like'] == 0].groupby('label')['top5'].mean(),
    'like (XGBoost)': gt[gt['w_like'] == 1].groupby('label')['top5'].mean(),
    'cook x like (new)': (gt2['rank'] <= 5).groupby(gt2['label']).mean()}).T
compare['all rated recipes'] = [gt[gt['w_like'] == 0]['top5'].mean(), gt[gt['w_like'] == 1]['top5'].mean(), (gt2['rank'] <= 5).mean()]
pair2 = gt2.pivot_table(index='u', columns='label', values='rank').dropna()
compare['liked ranked above disliked'] = [pair_win[0.0], pair_win[1.0],
                                          ((pair2['liked'] < pair2['disliked']) + 0.5 * (pair2['liked'] == pair2['disliked'])).mean()]
print('Share of requests where the recipe the user really rated is in the top 5 of its request:')
compare.round(3)

# %%
# scenario 6 with the new preference term
for u in [user_a, user_b]:
    res = recommend(u, pantry6, budget=5)
