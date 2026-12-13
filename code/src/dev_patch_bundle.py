# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev: add Food.com's ingredient dictionary, readable ingredient names and the original ingredient strings that the
cleaned lists dropped (with their prices) to the saved app (recipe_app_bundle/), exactly as the notebook's
make_bundle(..., ingr_dict=, display_name=, dropped=) now does, so the development scripts can use them before the
next notebook rebuild. Backs up the old bundle to results/dev_work/bundle_before_text_data.joblib.
usage: python dev_patch_bundle.py     (CPU, a few minutes; no Milestone 2 environment needed)"""
import ast, collections, os, re, shutil, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd, joblib
import recipe_app as ra
import exp_llm_baseline as X

T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
BUNDLE = os.path.join(HERE, '..', 'recipe_app_bundle')
backup = os.path.join(HERE, '..', 'results', 'dev_work', 'bundle_before_text_data.joblib')
if not os.path.exists(backup):
    shutil.copy(os.path.join(BUNDLE, ra.BUNDLE_FILE), backup)
B = joblib.load(os.path.join(BUNDLE, ra.BUNDLE_FILE))
B['match_cache'] = {}

# the cleaned lists and the column order, as in the notebook (ingr_cols = sorted ingredient ids of our recipes)
pp = pd.read_csv(X.foodcom_file('PP_recipes.csv'), usecols=['id', 'ingredient_ids']).set_index('id')
ids = [ast.literal_eval(s) for s in pp['ingredient_ids'].reindex(B['recipe_ids'])]
ingr_cols = np.unique(np.concatenate(ids))
assert len(ingr_cols) == len(B['col_name'])
I01 = B['ingredients_01']
for r in np.random.default_rng(0).integers(0, len(ids), 500):          # the bundle's matrix has these columns
    assert set(I01.indices[I01.indptr[r]:I01.indptr[r + 1]]) == set(np.searchsorted(ingr_cols, ids[r]).tolist())
clean_cols = [np.searchsorted(ingr_cols, l) for l in ids]

m = pd.read_pickle(X.foodcom_file('ingr_map.pkl'))
m = m[m['id'].isin(ingr_cols)]
ingr_dict = dict(zip(m['raw_ingr'].map(lambda s: ' '.join(str(s).lower().split())), np.searchsorted(ingr_cols, m['id'])))
log('dictionary: %d original strings' % len(ingr_dict))

raw = pd.read_csv(X.foodcom_file('RAW_recipes.csv'), usecols=['id', 'ingredients']).set_index('id').reindex(B['recipe_ids'])
raw_lists = [[' '.join(x.lower().split()) for x in ast.literal_eval(s)] for s in raw['ingredients']]
# readable name of each column: its most common original string
counts = collections.Counter(s for l in raw_lists for s in l)
best = {}
for s, c in counts.most_common():
    j = ingr_dict.get(s)
    if j is not None and j not in best:
        best[j] = s
display = np.array([best.get(j, B['col_name'][j]) for j in range(len(B['col_name']))], dtype=object)

rules = X.load_rules()
price_of = lambda s: next((rules['bls_price'](it) if it else rules['fallback_price']
                           for pat, it in rules['price_rules'] if re.search(pat, s)), rules['fallback_price'])
dropped = ra.dropped_ingredients(raw_lists, clean_cols, ingr_dict, price_of, staple_names=set(rules['staples']))
log('dropped original strings: %d uses in %d recipes (%.2f%%), %d distinct' % (
    dropped[0].nnz, (dropped[0].getnnz(axis=1) > 0).sum(), 100 * (dropped[0].getnnz(axis=1) > 0).mean(), len(dropped[1])))
ra.add_text_data(B, ingr_dict, display, dropped)
B['kitchen_choices'] = [n for n in B['kitchen_choices'] if len(ra.pantry_matches(B, n)) > 0]
size = ra.save_bundle(B, BUNDLE)
log('saved %s (%.0f MB)' % (BUNDLE, size))
import json
json.dump({'dictionary strings': len(ingr_dict), 'dropped uses': int(dropped[0].nnz),
           'recipes with a dropped string': int((dropped[0].getnnz(axis=1) > 0).sum()), 'recipes': len(raw_lists)},
          open(os.path.join(HERE, '..', 'results', 'dev_patch_bundle.json'), 'w'), indent=1)
