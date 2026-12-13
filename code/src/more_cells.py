# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # More Data and Other Ideas (Andrew)
#
# Everything here uses the Food.com split above (same test users and target ratings) without review features,
# so each change is compared with the same baseline ("Food.com, no reviews").
#
# 1. **Light users as training data.** Users with 6-10 ratings only count toward popularity. Here they also
#    become training examples (history = their first 5 ratings). The control removes them from the popularity
#    counts without training on them, which separates the two effects.
# 2. **More interactions from a later Food.com crawl (HUMMUS, Bölz et al. 2023).** It has 212,000 entries for
#    our recipes up to the end of our data that our data lacks. They carry the codes 6.0 and 2.5 instead of 1-5
#    stars (they are not ratings: the pairs it shares with our data have the same stars as ours), so they count
#    toward how often a recipe was used, never toward who liked it.
# 3. **Other ideas:** the hybrid factorization's score as a feature (trained without the target ratings, so it
#    cannot leak them), similarity to the last 3 recipes and seasonality, and "5 stars versus 4 or fewer" as the label.

# %%
R_fc = pref_fc['ratings']
cnt_fc = R_fc.groupby('user').size()
light_users = R_fc[R_fc['user'].isin(cnt_fc[cnt_fc.between(6, 10)].index)]
small_users = R_fc[R_fc['user'].isin(cnt_fc[cnt_fc <= 5].index)]
pref_res['control: popularity from users with <= 5 ratings'], _ = run_experiment(
    pref_fc, 10, 11, 10, 60, use_reviews=False, pool_ratings=small_users, label='control', verbose=False)
pref_res['+ users with 6-10 ratings as training'], _ = run_experiment(
    pref_fc, 10, 11, 10, 60, use_reviews=False, extra_train=light_users, label='light users', verbose=False)

# %%
hummus = hummus_interactions(globals(), R_fc)
print('HUMMUS interactions added: %d (from %d users)' % (len(hummus), hummus['user'].nunique()))
pool_plus = pd.concat([R_fc.assign(rating=R_fc['rating'].astype(float)), hummus], ignore_index=True)
pref_res['+ HUMMUS interactions'], S_app = run_experiment(pref_fc, 10, 11, 10, 60, use_reviews=False,
                                                          pool_ratings=pool_plus, label='app', verbose=False)

# %%
# other ideas (Food.com, no reviews)
_, bpr_score = run_bpr(pref_fc, S_fc, hybrid=True, train_targets=False, return_scorer=True, verbose=False)
f_bpr = lambda S_, u, r: {'bpr_hybrid_score': bpr_score(np.asarray(u), np.asarray(r))}
h_fc = S_fc['hist'].sort_values(['u', 'rank'])
last3 = h_fc[h_fc['y'] == 1].groupby('u').tail(3)
H3 = sparse.csr_matrix((np.ones(len(last3)), (last3['u'], last3['item'])), shape=(S_fc['n_u'], S_fc['n_items']))
p3_ing, p3_tag = normalize(H3 @ S_fc['ingr_t']).tocsr(), normalize(H3 @ S_fc['tags_t']).tocsr()
pool_fc = R_fc[~R_fc['user'].isin(set(h_fc['user']))]
month_counts = np.zeros((S_fc['n_items'], 12))
np.add.at(month_counts, (pool_fc['item'].values, pd.to_datetime(pool_fc['date']).dt.month.values - 1), 1)
season = (month_counts + 1) / (month_counts.sum(1, keepdims=True) + 12) * 12
end_month = pd.to_datetime(h_fc.groupby('u')['date'].max()).dt.month.reindex(range(S_fc['n_u'])).values - 1
f_recent = lambda S_, u, r: {'sim_ing_last3': row_dot(p3_ing, S_['ingr_t'], np.asarray(u), np.asarray(r)),
                             'sim_tag_last3': row_dot(p3_tag, S_['tags_t'], np.asarray(u), np.asarray(r)),
                             'season_ratio': season[np.asarray(r), end_month[np.asarray(u)]]}
pref_res['+ hybrid factorization score'], _ = run_experiment(pref_fc, 10, 11, 10, 60, S=S_fc, use_reviews=False,
                                                             extra_fn=f_bpr, label='bpr feature', verbose=False)
pref_res['+ last 3 recipes and season'], _ = run_experiment(pref_fc, 10, 11, 10, 60, S=S_fc, use_reviews=False,
                                                            extra_fn=f_recent, label='recent', verbose=False)
pref_res['label: 5 stars vs 4 or fewer'], _ = run_experiment(pref_fc, 10, 11, 10, 60, use_reviews=False, like_threshold=5,
                                                             label='5 stars', verbose=False)

# %%
more_rows = ['Food.com, no reviews', 'control: popularity from users with <= 5 ratings', '+ users with 6-10 ratings as training',
             '+ HUMMUS interactions', '+ hybrid factorization score', '+ last 3 recipes and season', 'label: 5 stars vs 4 or fewer']
more_table = pd.DataFrame([{'run': n, 'training targets': pref_res[n]['train_targets'],
                            'cook: HR@10': pref_res[n]['cook_hr10_uniform'],
                            'cook: HR@10 popularity-matched': pref_res[n]['cook_hr10_popular'],
                            'like: per-user AUC': pref_res[n]['like_per_user_auc'],
                            'popularity: per-user AUC': pref_res[n]['like_per_user_auc_popularity'],
                            'cooked and liked: HR@10': pref_res[n]['liked_hr10_cook_x_like']} for n in more_rows]).set_index('run').round(3)
more_table
