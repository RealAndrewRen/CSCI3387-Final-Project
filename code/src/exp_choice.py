# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev test of choice_lab on Food.com (+ HUMMUS interactions), then Allrecipes: run time, memory and results."""
import json, os, sys, time
import numpy as np, pandas as pd, psutil
from dev_env import load_env
import pref_lab, pref_data
from pref_lab import make_split
import choice_lab as cl

t0 = time.time()
proc = psutil.Process()
def log(msg):
    print('%-70s %6.0fs  %.2f GB' % (msg, time.time() - t0, proc.memory_info().rss / 1e9), flush=True)

ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
hummus = pref_data.hummus_interactions(ns, R)
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), hummus], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values)
log('split ready')
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=sub_day)
log('context ready (%d example users, %d ratings)' % (S['n_u'], len(C['E'])))
TR = cl.training_rows(C, 3, 3, 2)
log('training rows %d x %d' % TR['X'].shape)
res = {}
cols = list(TR['X'].columns)
first10 = list(pref_lab.pair_features(S, [0], [0], use_reviews=False).columns)
honest = [c for c in cols if c not in cl.LATER_DATA]
no_recency = [c for c in honest if c not in cl.RECENCY]
BIG = dict(n_estimators=3000, learning_rate=0.05, max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.7)
variants = {
    'A first-10 features (earlier cook model), uniform negatives': (first10, ('uniform',), None),
    'B choice features, uniform negatives': (honest, ('uniform',), None),
    'C2 choice features, uniform + popular + any negatives': (honest, ('uniform', 'popular', 'any'), None),
    'C2 big XGBoost': (honest, ('uniform', 'popular', 'any'), BIG),
    'D C2 without recency (for a person today)': (no_recency, ('uniform', 'popular', 'any'), None),
    'E C2 + counts over all dates (uses later data)': (cols, ('uniform', 'popular', 'any'), None),
}
models = {}
for name, (c, neg, prm) in variants.items():
    models[name] = cl.fit_choice(TR, c, neg, params=prm)
    log('fit %s (%d trees)' % (name, models[name].best_iteration + 1))
del TR
ev_val = cl.eval_sets(C, S['is_val'], n_pos=3000, seed=2)
log('val eval sets')
ev_test = cl.eval_sets(C, S['is_test'], n_pos=8000, seed=1)
log('test eval sets')
scorers = {'popularity so far': lambda X: X['t_pop_past_log'].values,
           'newest first': lambda X: -X['t_recipe_age'].values,
           'taste only (similar to liked)': lambda X: X['c_tag_like'].values + X['c_ing_like'].values}
scorers.update({n: cl.model_scorer(m) for n, m in models.items()})
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
val = cl.evaluate(ev_val, scorers, n_boot=50, segments=False)
vp = val.pivot(index='model', columns='test', values='HR@10'); vp['mean'] = vp.mean(axis=1); print(vp.round(3).to_string()); log('val evaluated')
test = cl.evaluate(ev_test, scorers)
print(test.pivot(index='model', columns='test', values='HR@10').round(3).to_string())
print(test[test['test'] == 'available'].drop(columns=['test']).set_index('model').round(3).to_string())
log('test evaluated')
json.dump({'val': val.to_dict('records'), 'test': test.to_dict('records')}, open('../results/exp_choice2.json', 'w'), indent=1, default=float)
imp = pd.Series(models['C2 choice features, uniform + popular + any negatives'].get_booster().get_score(importance_type='gain')).sort_values(ascending=False)
print(imp.head(15).round(1).to_string())
