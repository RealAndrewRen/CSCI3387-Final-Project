# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Success and failure examples for the report's improvement tasks:
1. the improved XGBoost against Milestone 2's on test ratings (results of exp_xgb.py): the disliked recipes it moved
   down the most and the liked ones it moved up the most (successes), and the reverse (failures);
2. the FoodOn audit: recipes where our word lists were wrong, by the labels.
usage: python exp_examples.py   (writes ../results/exp_examples.json)"""
import json, os
import numpy as np, pandas as pd
from dev_env import load_env, ROOT

ns = load_env()
test = ns['test'].reset_index(drop=True)
P = np.load(os.path.join(ROOT, 'results', 'dev_work', 'xgb_test_preds.npy'))
keys = list(json.load(open(os.path.join(ROOT, 'results', 'exp_xgb.json')))['rows'])
p_old, p_new = P[keys.index('V0')], P[keys.index('V2x5')]
F = pd.read_parquet(os.path.join(ROOT, 'results', 'dev_work', 'xgb_features.parquet'))
Fte = F[F['_split'] == 'test'].drop(columns='_split').reset_index(drop=True)
X = ns['X_test_df'].reset_index(drop=True)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name']).set_index('id')['name']
name = raw.reindex(ns['recipes']['id'].values).values
liked = test['y'].values == 1
d = p_new - p_old


def row(i, kind):
    return {'kind': kind, 'recipe': str(name[test['r'][i]]), 'stars': int(test['rating'][i]),
            'user_mean_first10': round(float(X['u_mean_rating'][i]), 2), 'user_std_first10': round(float(Fte['u_std'][i]), 2),
            'user_last3': round(float(Fte['u_last3'][i]), 2), 'user_low_share': round(float(Fte['u_frac_low'][i]), 2),
            'recipe_mean_stars': round(float(Fte['r_mean_stars'][i]), 2), 'recipe_star_spread': round(float(Fte['r_std_stars'][i]), 2)
            if np.isfinite(Fte['r_std_stars'][i]) else None, 'p_like_m2': round(float(p_old[i]), 3), 'p_like_new': round(float(p_new[i]), 3)}


out = {'xgb': []}
for kind, mask, order in [('success: disliked, moved down', ~liked, np.argsort(d)), ('success: liked, moved up', liked, np.argsort(-d)),
                          ('failure: disliked, moved up', ~liked, np.argsort(-d)), ('failure: liked, moved down', liked, np.argsort(d))]:
    picks = [i for i in order if mask[i]][:3]
    out['xgb'] += [row(i, kind) for i in picks]
# how often the change goes the right way
out['share_dislikes_moved_down'] = float((d[~liked] < 0).mean())
out['share_likes_moved_up'] = float((d[liked] > 0).mean())

# the FoodOn audit: where the word lists disagree with the labels
fo_dir = os.path.join(ROOT, 'results')
labels = {int(k): v for k, v in json.load(open(os.path.join(fo_dir, 'foodon_audit_labels.json'))).items()}
sample = json.load(open(os.path.join(fo_dir, 'foodon_audit_sample.json')))
import sys
sys.argv = ['exp_foodon.py']
src = open(os.path.join(ROOT, 'src', 'exp_foodon.py'), encoding='utf-8').read().split("mode = sys.argv[1]")[0]
g = {}
exec(src, g)
letter = dict(meat='M', dairy='D', egg='E', honey='H', gluten='G', nut='N')
misses = []
for s in sample:
    r = s['r']
    for grp, L in letter.items():
        truth, pred = L in labels[r], bool(g['rule'][grp][r])
        if truth != pred:
            misses.append({'recipe': s['name'], 'group': grp, 'error': 'missed' if truth else 'false alarm',
                           'ingredients': '; '.join(s['ingredients'])[:160]})
out['rule_misses'] = misses
json.dump(out, open(os.path.join(ROOT, 'results', 'exp_examples.json'), 'w'), indent=1)
print(json.dumps(out, indent=1)[:4000])
