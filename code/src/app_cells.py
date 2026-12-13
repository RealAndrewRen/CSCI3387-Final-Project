# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # Recommendations for a New Person, and an App (Andrew)
#
# Everything above recommends for people who are already in the dataset. This section is the part a new
# person would use: name a few recipes you like (and dislike), give your pantry and limits, and get a ranked
# list with a photo, the reason for each pick, what it uses from your pantry and what to buy. At the end, the same
# code runs as a small web app inside the notebook, where people can rate the picks and the app learns from them.
#
# The preference term mixes three signals: P(choose) x P(like), from the **choice model without recency** of the
# previous section (a person today cannot be matched to Food.com's feed of new recipes) times the like model trained
# on Food.com + HUMMUS; popularity; and similarity to the recipes the person named. It averages their ranks with
# weights 0.855, 0.095 and 0.05, chosen on 1,000 requests from validation users (development script
# `src/exp_pref_term.py`; the evaluator below explains the test). Neither model uses review features, because a new
# person has written no reviews.
#
# It also uses information from two larger Food.com crawls that other people published on Kaggle (we did not scrape
# sites ourselves: Allrecipes' robots.txt forbids scraping and machine-learning use, and these crawls already
# cover Food.com):
# - **HUMMUS**: its extra interactions are in the popularity and co-rater counts of the models.
# - **irkaal's Food.com crawl**: servings, photos and categories of our recipes.

# %%
# servings, photos and categories (irkaal's crawl)
details = foodcom_details(globals())
recipe_servings = details['servings']
recipe_photo, recipe_category = details['photo'], details['category']
print('recipes with servings: %.0f%%   with a photo: %.0f%%' % (100 * np.isfinite(recipe_servings).mean(),
                                                               100 * (recipe_photo != '').mean()))

# %% [markdown]
# The app's code is one file, `recipe_app.py`, which the next cell writes to disk. The cell after it saves
# everything the app needs (the two trained models, the review taster from "What Limits Performance", and the recipe
# data) to the folder `recipe_app_bundle/`, with a copy of `recipe_app.py`. With that folder, the app starts again
# in seconds, without rerunning this notebook (see the end of this section).

# %% writefile recipe_app.py

# %%
# save what the app needs
import os, sys, importlib, shutil, ast, re, collections
from IPython.display import HTML
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
import recipe_app as ra
importlib.reload(ra)

app_time_today = time_feats(C_fc, np.arange(C_fc['n_items']), np.full(C_fc['n_items'], C_fc['end_day'] + 1))
# Food.com's ingredient dictionary and the strings the cleaning dropped
app_raw_lists = [[' '.join(x.lower().split()) for x in ast.literal_eval(s)] for s in recipe_text['ingredients']]
app_clean_cols = [ingredients_01.indices[ingredients_01.indptr[r]:ingredients_01.indptr[r + 1]] for r in range(ingredients_01.shape[0])]
app_map = ingr_map[ingr_map['id'].isin(ingr_cols)]
app_ingr_dict = dict(zip(app_map['raw_ingr'].map(lambda s: ' '.join(str(s).lower().split())), np.searchsorted(ingr_cols, app_map['id'])))
app_display = {}
for s, _ in collections.Counter(s for l in app_raw_lists for s in l).most_common():
    if app_ingr_dict.get(s) is not None:
        app_display.setdefault(app_ingr_dict[s], s)
app_display = [app_display.get(j, col_name[j]) for j in range(len(col_name))]
app_price_of = lambda s: next((bls_price(it) if it else fallback_price for pat, it in price_rules if re.search(pat, s)), fallback_price)
app_dropped = ra.dropped_ingredients(app_raw_lists, app_clean_cols, app_ingr_dict, app_price_of, staple_names=set(staples))
print('original ingredient strings the cleaned lists dropped: %d, in %.1f%% of recipes' % (
    app_dropped[0].nnz, 100 * (app_dropped[0].getnnz(axis=1) > 0).mean()))
del app_raw_lists, app_clean_cols
app_bundle = ra.make_bundle(S_app, C_fc, app_time_today, choice_model=choice_today_model,
                            like_model=S_app['models_by_label']['app'][0], taster=taster, taster_vec=taster_vec,
                            taster_thr=taster_thr, recipe_name=recipe_name, recipe_ids=recipes['id'].values,
                            minutes=recipe_minutes, calories=recipe_calories, protein_g=recipe_protein_g,
                            servings=recipe_servings, photo=recipe_photo, category=recipe_category,
                            ingredients_01=ingredients_01, col_name=col_name, col_price=col_price, is_staple=is_staple,
                            banned_by_diet=banned_by_diet, ingr_dict=app_ingr_dict, display_name=app_display,
                            dropped=app_dropped)

# %% [markdown]
# ### Real requests: Reddit "what can I make with ..." posts
#
# Food.com has no pantries, so every test above builds its requests from a recipe someone rated. Real requests exist:
# people post on Reddit what they have and ask what to make, and others answer with dishes. We took 10,564 such posts
# from r/Cooking (the first week of every month, 2019-2024) and smaller cooking subreddits through the Arctic Shift
# archive, kept 2,364 whose title and first lines name ingredients the app knows and whose top-level comments suggest
# dishes, and split them by date: the oldest 70% train, the next 15% validation, the newest 15% test (development
# scripts `src/reddit_fetch.py` and `src/reddit_eval.py`). The next cell holds them as compressed data: the
# ingredients, the dishes suggested (with how many comments suggested each), the date and any limits, no post text.
#
# From the training posts the app learns which dishes people suggest for which ingredients: one logistic regression
# per dish suggested in 5 or more posts. For a request, a recipe's **dish** part is the probability of the most likely
# suggested dish its name contains, as a rank among the recipes that fit. A name holds every dish phrase in it:
# "chicken fried rice" is a fried rice and a rice as well. (The first version took only the longest phrase, which hid
# the shorter dishes people actually suggest; `src/exp_dish_embed.py`.) The weights of the score were then chosen on
# the validation posts (preference 0.5, kitchen 2, use soon 1, cost 0.25, dish 1; other users keeps 0.5, because no app
# ratings exist offline to learn it from). These are now the app's defaults.

# %% include reddit_data.py

# %%
# the dish model, from the training posts
import gzip, base64, json
reddit_requests = json.loads(gzip.decompress(base64.b64decode(REDDIT_B64)))
reddit_train = [{'ingredients': q['i'], 'dishes': q['d']} for q in reddit_requests if q['s'] == 'tr']
app_bundle['dish_model'] = ra.build_dish_model(reddit_train, recipe_name)
print('%d Reddit requests (%s); dish model: %d dishes, %d ingredients; %.0f%% of recipes name one of the dishes' % (
    len(reddit_requests), dict(collections.Counter(q['s'] for q in reddit_requests)), len(app_bundle['dish_model']['dishes']),
    len(app_bundle['dish_model']['ingredients']), 100 * (app_bundle['dish_model']['recipe_dish'].getnnz(axis=1) > 0).mean()))

# %%
# save the app
APP_DIR = os.environ.get('RECIPE_APP_DIR', 'recipe_app_bundle')
size_mb = ra.save_bundle(app_bundle, APP_DIR)
print('saved the app to %s/ (%.0f MB)' % (os.path.basename(os.path.normpath(APP_DIR)), size_mb))
if 'google.colab' in sys.modules:
    shutil.make_archive('recipe_app_bundle', 'zip', APP_DIR)
    print('to keep it, download recipe_app_bundle.zip from the Files pane (or copy it to Google Drive)')

def recommend_for_person(likes, dislikes=(), pantry=None, top_n=5, show=True, taste_weight=None, **limits):
    res = ra.recommend(app_bundle, likes, dislikes, pantry, taste_weight=taste_weight, **limits)
    if show:
        display(HTML(ra.results_html(app_bundle, res, top_n)))
    return res

# %%
# example 1: Tex-Mex fan
taco_fan = dict(likes=['chicken enchiladas', 'beef tacos', 'mexican rice'], dislikes=['tuna casserole'])
taco_pantry = {'chicken breast': None, 'onion': None, 'tortilla': None, 'cheddar': None, 'garlic': None,
               'tomato': 2, 'sour cream': 1}
res_taco = recommend_for_person(**taco_fan, pantry=taco_pantry, budget=8, max_minutes=45, min_servings=4)

# %%
# example 2: vegetarian baker
baker = dict(likes=['banana bread', 'chocolate chip cookies', 'blueberry muffins'])
baker_pantry = {'flour': None, 'sugar': None, 'butter': None, 'egg': None, 'milk': None, 'banana': 1, 'walnut': None}
res_baker = recommend_for_person(**baker, pantry=baker_pantry, budget=5, diet=['vegetarian'], min_servings=6)

# %%
# example 3: same pantry, two people
shared_pantry = {'chicken breast': None, 'onion': None, 'garlic': None, 'tomato': None, 'cheddar': None, 'tortilla': None,
                 'sour cream': None, 'butter': None, 'egg': None, 'flour': None, 'sugar': None, 'milk': None}
side_by_side = {}
for tw in [0.0, 0.5]:
    tops = {name: recommend_for_person(**person, pantry=shared_pantry, budget=5, taste_weight=tw, show=False)['recipes'][:5]
            for name, person in [('Tex-Mex fan', taco_fan), ('baker', baker)]}
    for name, top in tops.items():
        side_by_side[('taste_weight = %g' % tw, name)] = [recipe_name[r] for r in top]
    print('taste_weight = %g: the two top-5 lists share %d of 5 recipes' % (tw, len(set(tops['Tex-Mex fan']) & set(tops['baker']))))
pd.DataFrame(side_by_side, index=range(1, 6))

# %% [markdown]
# **The test posts.** Each test post goes through the app's own hard filter (its ingredients as the kitchen; its
# budget, time and diet if it states them, else $10 and no time limit). Reddit posters name no recipes they liked, so
# the preference part is popularity here. A recommended recipe is a hit if its name contains a dish the comments
# suggested. DishHit@10 is the share of posts with a hit in the top 10, for any suggested dish, for dishes of two or
# more words (such as "fried rice"), and for dishes suggested in two or more comments.

# %%
# Reddit test posts: the app's previous and new weights
def reddit_hits(q, cand, mode):
    ds = {'any': list(q['d']), 'specific': [d for d in q['d'] if ' ' in d], '2+ comments': [d for d, c in q['d'].items() if c >= 2]}[mode]
    pats = [re.compile(r'\b%ss?\b' % re.escape(d[:-1] if d.endswith('s') else d)) for d in ds]
    return np.array([any(p.search(' '.join(ra._words(recipe_name[r]))) for p in pats) for r in cand])

reddit_weights = {'previous weights': dict(preference=1, pantry=1, expiring=1, cost=0.5, others=0.5, dish=0),
                  'new weights (with dish)': dict(ra.DEFAULT_WEIGHTS)}
reddit_rng = np.random.default_rng(0)
reddit_rows = []
for q in [q for q in reddit_requests if q['s'] == 'te']:
    res = ra.rank_recipes(app_bundle, {g: None for g in q['i']}, lambda c: pd.Series(np.log1p(app_bundle['S']['pop_count'][np.asarray(c)])).rank(pct=True).values,
                          budget=q['b'], diet=q['diet'], max_minutes=q['m'])
    if not res['feasible']:
        continue
    cand, parts = res['recipes'], res['parts']
    hit = {m: reddit_hits(q, cand, m) for m in ('any', 'specific', '2+ comments')}
    if not hit['any'].any():
        continue
    scores = {k: sum(w[p] * parts[p].values * ra.SIGNS[i] for i, p in enumerate(ra.PARTS)) for k, w in reddit_weights.items()}
    # ties by popularity, then at random (not by the list's order, which already follows the app's score)
    scores['kitchen use only'] = parts['pantry'].values + 1e-6 * parts['preference'].values + 1e-9 * reddit_rng.random(len(cand))
    scores['random'] = reddit_rng.random(len(cand))
    for k, s in scores.items():
        top = np.argsort(-s, kind='stable')[:10]
        reddit_rows.append({'scoring': k, **{m: hit[m][top].any() if hit[m].any() else np.nan for m in hit}})
reddit_table = pd.DataFrame(reddit_rows).groupby('scoring', sort=False).mean()
print('%d test posts with a feasible recipe whose name contains a suggested dish' % (len(reddit_rows) // len(scores)))
reddit_table.round(3)

# %% [markdown]
# ## An evaluator, and Claude as a baseline ("Task X", Milestone 2 feedback)
# The feedback asked for a way to score whole recommendation lists that does not rely on a language model, and for
# the same requests to be put to Claude directly. We build 100 requests from test users of the app's split (never
# used to train its models). The person names the recipes they liked and disliked among their first ten ratings. The
# pantry is a recipe they rated 4-5 stars later, minus two ingredients, and two pantry items expire in 1-3 days. The
# budget covers the two missing ingredients, the time limit is that recipe's time, and half the requests add a diet
# the recipe meets.
#
# The evaluator reads only each recommended recipe's ingredient list and time. It applies the recommender's own diet
# word lists, pantry rule and BLS price rules, and reads every ingredient string through Food.com's own dictionary of
# original strings first (for any system), so "green onions" counts as the scallion in the pantry and "ice cubes" as a
# staple. Our system enforces those rules by design, so it cannot break a diet;
# Claude has to infer them from the request. Because the pantry gives the hidden recipe away, taste is tested
# separately: from the likes and dislikes alone, rank the hidden recipe among 99 random recipes the person never rated.
#
# Asking Claude needs an Anthropic API key and costs money, so that part runs only if you set `RUN_CLAUDE = True` in
# the cell below (and `ANTHROPIC_API_KEY`). The report gives Claude's results.

# %% include taskx.py

# %%
taskx_rules = dict(diets=diets, breaks_rule=breaks_rule, staples=staples, price_rules=price_rules, bls_price=bls_price,
                   fallback_price=fallback_price)
taskx_reqs = taskx_requests(app_bundle, S_app['hist'], S_app['targ'], np.flatnonzero(S_app['is_test']), n=100)
taskx_our_lists = taskx_ours(ra, app_bundle, taskx_reqs)
RUN_CLAUDE = False       # True needs ANTHROPIC_API_KEY (about 200 paid calls)
claude_free, claude_rank = {}, {}
if RUN_CLAUDE and os.environ.get('ANTHROPIC_API_KEY'):
    try:
        import anthropic
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'anthropic'], check=True)
        import anthropic
    claude_client = anthropic.Anthropic()
    for q, o in zip(taskx_reqs, taskx_our_lists):
        ans, note = taskx_ask_claude_api(taskx_prompt_free(q), TASKX_FREE_SCHEMA, claude_client)
        if ans is not None:
            claude_free[q['id']] = ans
        ans, note = taskx_ask_claude_api(taskx_prompt_rank(q, o['candidates'], app_bundle), TASKX_RANK_SCHEMA, claude_client)
        if ans is not None:
            claude_rank[q['id']] = ans
taskx_table, taskx_taste, taskx_random = taskx_evaluate(
    taskx_rules, app_bundle, taskx_reqs, taskx_our_lists, lambda r: ast.literal_eval(recipe_text['ingredients'].iloc[r]),
    claude_free, claude_rank)
print('%d requests, %d with a diet; median budget $%.0f, median time limit %d min. Random order in the taste test: '
      'HR@10 = %.2f' % (len(taskx_reqs), sum(bool(q['diet']) for q in taskx_reqs), np.median([q['budget'] for q in taskx_reqs]),
                        np.median([q['max_minutes'] for q in taskx_reqs]), taskx_random))
display(taskx_table.round(3).T)
taskx_taste.round(3)

# %% [markdown]
# ## The app
#
# The cell below opens the recommender as a web page inside the notebook (Gradio; in Colab it appears under the
# cell). Pick recipes you like from the searchable lists (or type any words from a recipe name), pick what is in your
# kitchen and what must be used soon, set your limits, and press **Recommend**. Nothing leaves the notebook (no
# public link).
#
# Under the cards, a line names other trade-offs: the cheapest, the one that uses the most of your kitchen and the
# closest match among the recipes no other fitting recipe beats on every part of the score.
#
# **Rate the picks.** In the *Rate* tab, mark each pick 👍 or 👎 and press **Save ratings**. The app learns in
# two ways:
# - **For you, at once:** a recipe you rate up joins your likes and one you rate down joins your dislikes, so your
#   profile (taste similarity, favorite authors) changes and the list is recomputed.
# - **For everyone, over time:** every rating is saved in `recipe_app_bundle/feedback.csv`. From all saved ratings,
#   a logistic regression refits how much each part of the score counts: preference, pantry use, expiring food,
#   cost, what other app users thought of the recipe, and the suggested dish. The learned weights are mixed with the
#   defaults (learned on the Reddit validation posts above), and they count as much as the defaults after 50 ratings.
#
# **After cooking**, tell it how it went in plain words (*Cooked* tab): the taster from "What Limits Performance"
# reads your note and shows whether it thinks you liked the recipe; confirm or correct it, and the recipe moves to your
# likes or dislikes. Only the verdict is saved, not the note.
#
# **Profile tab:** save your inputs under a name and load them next time, or ask for recipes to rate when you cannot
# think of any (popular recipes whose ratings are divided).
#
# **Starting the app later without retraining:** keep the folder `recipe_app_bundle/` (in Colab, download
# `recipe_app_bundle.zip`). Then, on a computer with Python, run `python recipe_app_bundle/recipe_app.py`. In a new
# Colab session, upload and unzip it and run
# `import sys; sys.path.insert(0, 'recipe_app_bundle'); import recipe_app; recipe_app.launch('recipe_app_bundle')`.

# %%
import subprocess
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
try:
    import gradio as gr
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gradio'], check=False)
    try:
        import gradio as gr
    except ImportError:
        gr = None

if gr is not None:
    ra.attach(app_bundle, APP_DIR)
    print(ra.learning_status(app_bundle).replace('**', ''))
    web_app = ra.launch(app_bundle)
else:
    print('Gradio could not be installed; call recommend_for_person(...) as in the examples above.')
