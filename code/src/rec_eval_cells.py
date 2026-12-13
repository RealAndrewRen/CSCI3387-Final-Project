# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).

# %% [markdown]
# ## Toy-problem scenarios
# Each scenario below is one of the behaviors described in the toy problem (Section 1.1 of the report).
# The users are test users: the system only knows their first k ratings.

# %%
test_user_list = np.flatnonzero(is_test)
user_a, user_b = test_user_list[0], test_user_list[1]

def show_history(u):
    h = history[history['u'] == u]
    print('user %d, first %d ratings: ' % (u, k) + '; '.join('%s (%d)' % (recipe_name[r], s) for r, s in zip(h['r'], h['rating'])))

show_history(user_a)

# %%
# 1. pantry meal, $5 for extras
res = recommend(user_a, {'rice': None, 'egg': None, 'spinach': None, 'soy sauce': None}, budget=5)

# %%
# 2. $0 budget: pantry only
pantry2 = {'chicken breast': None, 'pasta': None, 'diced tomato': None, 'garlic': None, 'spinach': None}
res = recommend(user_a, pantry2, budget=0)
# 2b. the spinach expires tomorrow
res = recommend(user_a, {**pantry2, 'spinach': 1}, budget=0)

# %%
# 3. vegan
res = recommend(user_a, {'black bean': None, 'rice': None, 'onion': None, 'garlic': None, 'tomato': None},
                budget=5, diet=['vegan'])

# %%
# 4. conflicting limits
res = recommend(user_a, {'rice': None, 'egg': None}, budget=3, min_protein_g=50, max_minutes=15, max_calories=500)

# %%
# 5. nut allergy and gluten-free
res = recommend(user_a, {'peanut butter': None, 'banana': None, 'honey': None, 'rice': None, 'chicken breast': None},
                budget=5, diet=['nut-free', 'gluten-free'])

# %%
# 6. same pantry, two users
pantry6 = {'chicken breast': None, 'onion': None, 'garlic': None, 'tomato': None, 'cheddar': None, 'tortilla': None,
           'sour cream': None, 'butter': None, 'egg': None, 'flour': None, 'sugar': None, 'milk': None}
for u in [user_a, user_b]:
    show_history(u)
    res = recommend(u, pantry6, budget=5)

# %% [markdown]
# ## Checking the system on random requests
# 200 random requests (random test user, 5-14 common pantry items, random diets and limits). For every request
# we check that the top 5 obey every limit and, when nothing is feasible, that each suggested change really
# works. As an extra check that does not reuse the ingredient lists, we also look for diet words in the
# **recipe names** of the recommendations (e.g. "chicken" in a vegetarian list).

# %%
n_checks = 200
common = [j for j in np.argsort(-uses) if not is_staple[j]][:300]
check_rng = np.random.default_rng(7)
check_log = []
name_flags = []
for i in range(n_checks):
    u = check_rng.choice(test_user_list)
    pantry = {col_name[j]: (int(check_rng.integers(0, 6)) if check_rng.random() < 0.3 else None)
              for j in check_rng.choice(common, check_rng.integers(5, 15), replace=False)}
    diet = list(check_rng.choice(list(diets), check_rng.integers(0, 3), replace=False))
    req = dict(budget=float(check_rng.choice([0, 3, 5, 10, 20])), max_minutes=check_rng.choice([None, 15, 30, 60]),
               min_protein_g=check_rng.choice([None, None, 20, 40]), max_calories=check_rng.choice([None, None, 400, 700]))
    res = rank_recipes(u, pantry, diet=diet, **req)
    entry = {'feasible': res['feasible'] > 0, 'diet': ', '.join(diet)}
    if res['feasible'] == 0:
        entry['suggestions'] = len(res['suggestions'])
        entry['suggestions_that_work'] = sum(rank_recipes(u, pantry, diet=diet, **{**req, **new})['feasible'] > 0
                                             for _, new, _ in res['suggestions'])
    else:
        top = res['recipes'][:5]
        entry['over_budget'] = int((res['cost'][:5] > req['budget'] + 1e-9).sum())
        entry['too_long'] = int((recipe_minutes[top] > req['max_minutes']).sum()) if req['max_minutes'] else 0
        entry['low_protein'] = int((recipe_protein_g[top] < req['min_protein_g']).sum()) if req['min_protein_g'] else 0
        entry['too_many_calories'] = int((recipe_calories[top] > req['max_calories']).sum()) if req['max_calories'] else 0
        entry['diet_rule_broken'] = int(sum(banned_by_diet[d][top].sum() for d in diet))
        for r in top:
            for d in diet:
                if any(breaks_rule(recipe_name[r], g) for g in diets[d]):
                    name_flags.append({'diet': d, 'recipe': recipe_name[r], 'ingredients': '; '.join(raw_ingredients[r])})
        # does the expiring-food term matter?
        if any(days is not None and days <= 3 for days in pantry.values()):
            res0 = rank_recipes(u, pantry, diet=diet, **req, w_expiring=0)
            entry['expiring_share_with'] = res['uses_expiring'][:5].mean()
            entry['expiring_share_without'] = res0['uses_expiring'][:5].mean()
        # does the preference term matter?
        other = rank_recipes(check_rng.choice(test_user_list), pantry, diet=diet, **req)
        entry['top5_overlap_other_user'] = len(set(top) & set(other['recipes'][:5])) / len(set(top) | set(other['recipes'][:5]))
    check_log.append(entry)
check_log = pd.DataFrame(check_log)
feas = check_log[check_log['feasible']]
infeas = check_log[~check_log['feasible']]
print('requests: %d   feasible: %d   infeasible: %d' % (len(check_log), len(feas), len(infeas)))
print('violations in the top 5 of feasible requests: budget %d, time %d, protein %d, calories %d, diet rules %d' % (
    feas['over_budget'].sum(), feas['too_long'].sum(), feas['low_protein'].sum(), feas['too_many_calories'].sum(), feas['diet_rule_broken'].sum()))
print('infeasible requests: %d suggested changes, %d of them really make a recipe possible' % (
    infeas['suggestions'].sum(), infeas['suggestions_that_work'].sum()))
print('top 5 using soon-to-expire food: %.0f%% with the expiring term, %.0f%% without' % (
    100 * feas['expiring_share_with'].mean(), 100 * feas['expiring_share_without'].mean()))
print("average overlap of two users' top 5 for the same request: %.2f (1 = identical lists)" % feas['top5_overlap_other_user'].mean())
print('recommended recipes whose NAME contains a word the diet forbids: %d' % len(name_flags))
display(pd.DataFrame(name_flags).drop_duplicates())

# %%
# Food.com's diet tags vs our rules
tag_sets = [set(t) for t in tag_lists]
tag_rows, tag_examples = [], []
for d in diets:
    tagged = np.array([d in t for t in tag_sets])
    if tagged.sum() == 0:
        continue
    flagged = np.flatnonzero(tagged & banned_by_diet[d])
    tag_rows.append({'tag': d, 'recipes with the tag': int(tagged.sum()), 'tagged but our rules exclude': len(flagged),
                     'share': round(len(flagged) / tagged.sum(), 3)})
    for r in flagged[:4]:
        bad = [col_name[j] for j in recipe_cols[r] if any(group_cols[g][j] for g in diets[d])]
        tag_examples.append({'tag': d, 'recipe': recipe_name[r], 'ingredients that break the rule': ', '.join(bad)})
display(pd.DataFrame(tag_rows))
display(pd.DataFrame(tag_examples))

# %% [markdown]
# ## Does the preference term pick what users like, inside the constraints?
# Food.com has no pantries, so we build one around a recipe a test user actually rated later (after their
# first k): the pantry is that recipe's ingredients minus two, the budget covers those two, and the time limit
# is the recipe's own time. We then ask where the system ranks the rated recipe among everything else the
# pantry allows, with the preference term on (w_like = 1) and off (w_like = 0). We do this for one liked and
# one disliked recipe per user.

# %%
n_gt_users = 300
both = test.groupby('u')['y'].agg(lambda s: s.nunique() == 2)
gt_rng = np.random.default_rng(3)
gt_rows = []
for u in gt_rng.choice(both[both].index.values, n_gt_users, replace=False):
    ex_u = test[test['u'] == u]
    for label, pool in [('liked', ex_u[ex_u['y'] == 1]), ('disliked', ex_u[ex_u['y'] == -1])]:
        i = gt_rng.integers(len(pool))
        r, when, at = pool['r'].values[i], pool['date'].values[i], pool['rank'].values[i]
        own = [j for j in recipe_cols[r] if not is_staple[j]]
        if len(own) < 4:
            continue
        drop = set(gt_rng.choice(own, 2, replace=False))
        pantry = {col_name[j]: None for j in own if j not in drop}
        for w in [0.0, 1.0]:
            res = rank_recipes(u, pantry, budget=col_price[list(drop)].sum() + 0.01, max_minutes=recipe_minutes[r], w_like=w,
                               pref_fn=lambda uu, c: preference(uu, c, when, at))
            pos = np.flatnonzero(res['recipes'] == r) if res['feasible'] else []
            gt_rows.append({'u': u, 'label': label, 'w_like': w, 'feasible': res['feasible'],
                            'rank': pos[0] + 1 if len(pos) else np.nan})
gt = pd.DataFrame(gt_rows).dropna()
gt['top5'] = gt['rank'] <= 5
gt['top1'] = gt['rank'] == 1
gt_summary = gt.groupby(['label', 'w_like']).agg(requests=('rank', 'size'), median_feasible=('feasible', 'median'),
                                                 median_rank=('rank', 'median'), in_top1=('top1', 'mean'), in_top5=('top5', 'mean')).round(3)
pair = gt.pivot_table(index=['u', 'w_like'], columns='label', values='rank').dropna()
pair_win = ((pair['liked'] < pair['disliked']) + 0.5 * (pair['liked'] == pair['disliked'])).groupby('w_like').mean()
print('users with both requests feasible: %d' % (len(pair) // 2))
print('liked recipe ranked higher than the disliked one: %.1f%% without the preference term, %.1f%% with it' % (
    100 * pair_win[0.0], 100 * pair_win[1.0]))
gt_summary
