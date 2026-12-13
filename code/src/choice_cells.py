# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # Predicting Choice: Which Recipe Will a Person Cook Next? (Andrew)
#
# The previous section showed that liked-vs-disliked is decided mostly after the meal. *Which* recipe a person
# picks is decided before it, and it is what a recommender needs most. This section builds a choice model and asks
# for more than one good number. A **robust** model should:
#
# 1. **Pass an honest test.** Each hidden choice (a recipe the user rated at their 11th-60th rating) is ranked
#    against 99 recipes that **already existed on that day** and that the user never rated (HR@10 = share of hidden
#    choices in the top 10). Features use only what was known that day: the user's earlier ratings, other users'
#    activity before that day, recipe content and author. Counts over the whole dataset are not allowed here.
# 2. **Hold up when the alternatives are popular.** The same test with the 99 recipes drawn by popularity, so
#    "popular means chosen" no longer works.
# 3. **Hold up on the usual test.** 99 recipes drawn from all recipes, as in the earlier sections (this also
#    includes recipes posted after that day).
# 4. **Hold up across users, recipes, times and datasets**: a user-level bootstrap interval, new vs established
#    recipes, short vs long histories, earlier vs later dates, and Allrecipes as a second dataset.
#
# Candidate models are chosen on validation users by their average HR@10 over the three tests; only the chosen
# models are scored on test users.

# %%
# training rows: each choice and 8 recipes not chosen
TR_fc = training_rows(C_fc, n_uniform=3, n_popular=3, n_any=2)
cols_all = list(TR_fc['X'].columns)
cols_first10 = list(pair_features(S_app, [0], [0], use_reviews=False).columns)
cols_choice = [c for c in cols_all if c not in LATER_DATA]          # nothing from after the day
cols_today = [c for c in cols_choice if c not in RECENCY]            # also usable for a person today
print('training rows: %d (%d chosen); features: %d; XGBoost trains on the %s' % (
    len(TR_fc['y']), TR_fc['y'].sum(), len(cols_all), xgb_device().upper().replace('CUDA', 'GPU')))
variants = {
    'cook model features (first 10 ratings), uniform negatives': (cols_first10, ('uniform',)),
    'choice features, uniform negatives': (cols_choice, ('uniform',)),
    'choice features, uniform + popular negatives': (cols_choice, ('uniform', 'popular')),
    'choice features, uniform + popular + any negatives': (cols_choice, ('uniform', 'popular', 'any')),
    'choice features without recency (for a person today)': (cols_today, ('uniform', 'popular', 'any')),
    'choice features + counts over all dates (uses later data)': (cols_all, ('uniform', 'popular', 'any')),
}
choice_models = {name: fit_choice(TR_fc, c, neg) for name, (c, neg) in variants.items()}
del TR_fc
gc.collect()

def like_sum(X):
    return sum(X[c].values for c in X.columns if c.startswith('c_') and c.endswith('_like'))

choice_baselines = {'popularity so far': lambda X: X['t_pop_past_log'].values,
                    'newest first': lambda X: -X['t_recipe_age'].values,
                    'taste only (similar to earlier liked recipes)': like_sum}

# %%
# choose on validation users
ev_val_fc = eval_sets(C_fc, S_app['is_val'], n_pos=3000, seed=2)
choice_val = evaluate(ev_val_fc, {**choice_baselines, **{n: model_scorer(m) for n, m in choice_models.items()}},
                      n_boot=50, segments=False)
del ev_val_fc
choice_val_table = choice_val.pivot(index='model', columns='test', values='HR@10')[['available', 'available-popular', 'all-recipes']]
choice_val_table['average'] = choice_val_table.mean(axis=1)
honest_candidates = [n for n in variants if n.startswith('choice features') and 'later data' not in n and 'person today' not in n]
best_choice = choice_val_table.loc[honest_candidates, 'average'].idxmax()
choice_model = choice_models[best_choice]
choice_today_model = choice_models['choice features without recency (for a person today)']
print('chosen on validation users:', best_choice)
choice_val_table.sort_values('average', ascending=False).round(3)

# %%
# test users, with bootstrap intervals
ev_test_fc = eval_sets(C_fc, S_app['is_test'], n_pos=8000, seed=1)
show_models = ['cook model features (first 10 ratings), uniform negatives', 'choice features, uniform negatives', best_choice,
               'choice features without recency (for a person today)', 'choice features + counts over all dates (uses later data)']
choice_test = evaluate(ev_test_fc, {**choice_baselines, **{n: model_scorer(choice_models[n]) for n in dict.fromkeys(show_models)}})
choice_table = choice_test.pivot(index='model', columns='test', values='HR@10')[['available', 'available-popular', 'all-recipes']]
choice_table['average'] = choice_table.mean(axis=1)
avail = choice_test[choice_test['test'] == 'available'].set_index('model')
choice_table['HR@10 available, 95% CI'] = ['[%.3f, %.3f]' % (avail.loc[m, 'HR@10 low'], avail.loc[m, 'HR@10 high']) for m in choice_table.index]
choice_table['NDCG@10 available'] = avail['NDCG@10']
choice_table = choice_table.loc[list(choice_baselines) + list(dict.fromkeys(show_models))].round(3)
choice_table

# %%
# HR@10 by segment
seg_cols = ['new recipes (<5 earlier ratings)', 'established recipes', 'short history (ranks 11-20)', 'long history (ranks 21-60)',
            'earlier half of dates', 'later half of dates']
pos_t, Xp_t = ev_test_fc['pos'], ev_test_fc['Xp']
is_new, is_short = Xp_t['t_pop_past_log'].values < np.log1p(5), pos_t['rank'].values < 20
is_late = pos_t['day'].values >= np.median(pos_t['day'].values)
seg_share = pd.DataFrame([[is_new.mean(), 1 - is_new.mean(), is_short.mean(), 1 - is_short.mean(), 1 - is_late.mean(), is_late.mean()]],
                         columns=seg_cols, index=['share of hidden choices'])
choice_segments = pd.concat([seg_share, avail.loc[choice_table.index, seg_cols]]).round(3)
choice_segments

# %%
# gain importance (top 15)
import matplotlib.pyplot as plt
gain = pd.Series(choice_model.get_booster().get_score(importance_type='gain')).sort_values()[-15:]
fig, ax = plt.subplots(figsize=(7, 4.8))
ax.barh(gain.index, gain.values, color='#2a78b5', height=0.6)
ax.set_xlabel('gain (average loss reduction per split)')
ax.set_title('Choice model: the 15 most useful features')
ax.spines[['top', 'right']].set_visible(False)
ax.grid(axis='x', color='#e5e5e5'); ax.set_axisbelow(True)
plt.tight_layout(); plt.show()

# %%
# successes and failures
sp = model_scorer(choice_model)(ev_test_fc['Xp'])
P_av = ev_test_fc['protocols']['available']
neg_s = model_scorer(choice_model)(P_av['Xn'])
rank_av = ranks_of(sp, P_av['grp'], neg_s)
pos_av = ev_test_fc['pos']
def last3_names(u, k):
    E_ = C_fc['E']
    rows = E_.iloc[C_fc['first_row'][u] + max(0, k - 3): C_fc['first_row'][u] + k]
    return '; '.join(recipe_name[i] for i in rows['item'])
def example_rows(idx):
    return pd.DataFrame({'last 3 recipes before': [last3_names(pos_av['u'][i], pos_av['rank'][i]) for i in idx],
                         'hidden choice': [recipe_name[pos_av['item'][i]] for i in idx],
                         'place among 100': rank_av[idx] + 1,
                         'earlier ratings of it (others)': np.expm1(ev_test_fc['Xp']['t_pop_past_log'].values[idx]).round().astype(int),
                         'recipes by this author they rated before': ev_test_fc['Xp']['c_author_n'].values[idx].astype(int)})
rng_ex = np.random.default_rng(5)
first_place = np.flatnonzero(rank_av == 0)
far = np.flatnonzero(rank_av >= 50)
choice_success = example_rows(rng_ex.choice(first_place, 5, replace=False))
choice_failure = example_rows(rng_ex.choice(far, 5, replace=False))
print('hidden choices ranked first: %.1f%%; outside the top 50: %.1f%%' % (100 * len(first_place) / len(sp), 100 * len(far) / len(sp)))
display(choice_success)
choice_failure

# %%
# Allrecipes
del ev_test_fc, P_av, neg_s
gc.collect()
C_ar = build_context(pref_ar, S_ar, pref_ar['ratings'])
TR_ar = training_rows(C_ar, n_uniform=3, n_popular=3, n_any=2)
cols_ar = list(TR_ar['X'].columns)
ar_variants = {k: v for k, v in variants.items() if k in show_models}
ar_models = {}
for name, (c, neg) in ar_variants.items():
    keep_cols = [x for x in c if x in cols_ar]
    ar_models[name] = fit_choice(TR_ar, keep_cols, neg)
del TR_ar
ev_ar = eval_sets(C_ar, S_ar['is_test'], n_pos=8000, seed=1)
choice_ar = evaluate(ev_ar, {**choice_baselines, **{n: model_scorer(m) for n, m in ar_models.items()}}, segments=False)
del ev_ar, C_ar
gc.collect()
choice_ar_table = choice_ar.pivot(index='model', columns='test', values='HR@10')[['available', 'available-popular', 'all-recipes']]
choice_ar_table['average'] = choice_ar_table.mean(axis=1)
av_ar = choice_ar[choice_ar['test'] == 'available'].set_index('model')
choice_ar_table['HR@10 available, 95% CI'] = ['[%.3f, %.3f]' % (av_ar.loc[m, 'HR@10 low'], av_ar.loc[m, 'HR@10 high']) for m in choice_ar_table.index]
choice_ar_table = choice_ar_table.loc[list(choice_baselines) + list(ar_models)].round(3)
choice_ar_table
