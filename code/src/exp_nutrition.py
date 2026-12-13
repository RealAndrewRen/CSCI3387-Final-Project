# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task B3: implausible nutrition. Food.com divides a recipe's nutrition by its servings; where the author gave none,
the "per serving" numbers are for the whole recipe. The app now treats more than 2,000 kcal or 120 g of protein per
serving as unknown nutrition: such recipes fail protein and calorie limits, and their cards say so. This script records
how many recipes that affects, how often their servings are unknown, and what it changes for a protein limit.
usage: python exp_nutrition.py  (CPU; writes ../results/exp_nutrition.json)"""
import json, os, shutil, sys, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import recipe_app as ra
from pref_data import kaggle_file

tmp = tempfile.mkdtemp()
shutil.copy(os.path.join(HERE, '..', 'recipe_app_bundle', ra.BUNDLE_FILE), tmp)
B = ra.load_bundle(tmp)
ok = B['nutrition_ok']
ir = pd.read_parquet(kaggle_file('irkaal/foodcom-recipes-and-reviews', 'recipes.parquet'), columns=['RecipeId', 'RecipeServings'])
ir = ir.dropna(subset=['RecipeId']).drop_duplicates('RecipeId')
sv = ir.set_index(ir['RecipeId'].astype(int))['RecipeServings'].reindex(B['recipe_ids']).values
lk, ds, kit, soon, bud, mins, serv, prot, cal, diet = ra.EXAMPLES[0]
pantry = {**{k: None for k in kit}, **{k: 2 for k in soon}}
with_flags = ra.recommend(B, lk, ds, pantry, budget=30, min_protein_g=60)
B_old = dict(B); B_old.pop('nutrition_ok')
without = ra.recommend(B_old, lk, ds, pantry, budget=30, min_protein_g=60)
res = {'recipes': int(len(ok)), 'flagged': int((~ok).sum()), 'flagged_pct': float(100 * (~ok).mean()),
       'over_2000_kcal': int((B['calories'] > 2000).sum()), 'over_120_g_protein': int((B['protein_g'] > 120).sum()),
       'servings_unknown_flagged_pct': float(100 * np.isnan(sv[~ok]).mean()),
       'servings_unknown_others_pct': float(100 * np.isnan(sv[ok]).mean()),
       'protein60_feasible_before': int(without['feasible']), 'protein60_feasible_after': int(with_flags['feasible']),
       'protein60_flagged_before': int(sum(not ok[r] for r in without['recipes'])),
       'protein60_top5_before': [B['recipe_name'][r] for r in without['recipes'][:5]],
       'protein60_top5_after': [B['recipe_name'][r] for r in with_flags['recipes'][:5]]}
json.dump(res, open(os.path.join(HERE, '..', 'results', 'exp_nutrition.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
