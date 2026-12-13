# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (improving the choice model): a ranking objective, and a test against the whole catalog.
1. Ranking objective. The robust choice model is an XGBoost classifier on chosen recipes and sampled negatives (3
   uniform among recipes that existed that day, 3 by popularity, 2 from all recipes). Here the same rows, features
   and negatives train XGBoost rankers that compare each chosen recipe only with its own negatives (rank:pairwise and
   rank:ndcg). All are compared on validation users (3,000 hidden choices, seed 2, as in the notebook) and tested on
   the notebook's 8,000 test choices (seed 1) with the three tests of the choice section.
2. The whole catalog (task C1). For random test choices, the chosen recipe is ranked against every recipe that
   existed that day and that the user never rated (tens of thousands), for the robust model, the best ranker and
   popularity so far.
It also writes validation requests for tuning the app's preference term (../results/llm_baseline/val_requests.json):
built like the evaluator's requests, from validation users of the app's split.
usage: python exp_choice_rank.py   (loads the Milestone 2 environment: run alone; about an hour;
       writes ../results/exp_choice_rank.json)"""
import json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np, pandas as pd
from xgboost import XGBRanker
from dev_env import load_env
import pref_data
from pref_lab import make_split, XGB
import choice_lab as cl
from taskx import taskx_requests

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
BUNDLE = os.path.join(HERE, '..', 'recipe_app_bundle')
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
FULL_MINUTES = float(os.environ.get('FULL_MINUTES', 30))     # time budget for the whole-catalog test
N_FULL = int(os.environ.get('N_FULL', 400))

ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)            # = S_app in the notebook

# ---- validation requests for the app's preference term (validation users never train the app's models' weights
#      choice: they only choose early stopping / variants, as everywhere in the notebook)
VAL_REQ = os.path.join(RESULTS, 'llm_baseline', 'val_requests.json')
if not os.path.exists(VAL_REQ):
    sys.path.insert(0, BUNDLE)
    import recipe_app as ra, joblib
    B = joblib.load(os.path.join(BUNDLE, ra.BUNDLE_FILE))
    assert len(B['recipe_name']) == S['n_items']
    val_reqs = taskx_requests(B, S['hist'], S['targ'], np.flatnonzero(S['is_val']), n=1000, seed=11)
    json.dump(val_reqs, open(VAL_REQ, 'w'))
    log('%d validation requests written' % len(val_reqs))
    del B

# ---- the choice context and rows, as in the notebook
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values)
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=sub_day)
TR = cl.training_rows(C, 3, 3, 2)
honest = [c for c in TR['X'].columns if c not in cl.LATER_DATA]
ev_val = cl.eval_sets(C, S['is_val'], n_pos=3000, seed=2)
ev_test = cl.eval_sets(C, S['is_test'], n_pos=8000, seed=1)
log('%d training rows (%d chosen), %d features; evaluation sets built' % (len(TR['y']), TR['y'].sum(), len(honest)))


TREES = [50, 100, 200, 400, 700, 1000]


def fit_ranker(objective, seed=0):
    """XGBoost ranker: each chosen recipe against its own negatives (every pair in a group). Early stopping on the
    validation groups' NDCG does not work here: groups of at most 9 recipes start near NDCG 1 and the curve is flat, so
    it keeps the first tree. Instead 1,000 trees are trained, and the number used is chosen below by validation HR@10."""
    X, y, val, g = TR['X'][honest], TR['y'], TR['val'], TR['grp']
    idx = np.flatnonzero(~val)
    idx = idx[np.argsort(g[idx], kind='stable')]                  # XGBoost needs each group's rows together
    p = {k: v for k, v in XGB.items() if k not in ('eval_metric', 'early_stopping_rounds')}
    p.update(random_state=67 + seed, device=cl.xgb_device(), lambdarank_pair_method='mean', lambdarank_num_pair_per_sample=8)
    m = XGBRanker(objective=objective, **p)
    m.fit(X.iloc[idx], y[idx], qid=g[idx], verbose=False)
    m.set_params(device='cpu')
    m.feature_cols_ = list(honest)
    return m


def ranker_scorer(m, k):
    return lambda Xf: m.predict(Xf[m.feature_cols_], iteration_range=(0, k))


t = time.time()
models = {'classifier (the robust choice model)': cl.fit_choice(TR, honest, ('uniform', 'popular', 'any'))}
log('classifier fitted (%.0fs, %d trees)' % (time.time() - t, models['classifier (the robust choice model)'].best_iteration + 1))
rankers = {}
for obj in ['rank:pairwise', 'rank:ndcg']:
    t = time.time()
    rankers['ranker, %s' % obj] = fit_ranker(obj)
    log('ranker %s fitted (%.0fs, 1000 trees)' % (obj, time.time() - t))
del TR
popularity = {'popularity so far': lambda X: X['t_pop_past_log'].values}
# the number of trees of each ranker: best average HR@10 on validation users
n_trees = {}
for name, m in rankers.items():
    curve = {}
    for k in TREES:
        r = cl.evaluate(ev_val, {name: ranker_scorer(m, k)}, n_boot=1, segments=False)
        curve[k] = float(r['HR@10'].mean())
    n_trees[name] = max(curve, key=curve.get)
    log('%s: validation average HR@10 by trees %s -> %d trees' % (name, {k: round(v, 3) for k, v in curve.items()}, n_trees[name]))
scorers = {'classifier (the robust choice model)': cl.model_scorer(models['classifier (the robust choice model)']),
           **{name: ranker_scorer(m, n_trees[name]) for name, m in rankers.items()}}


def table(ev, sc, n_boot):
    res = cl.evaluate(ev, sc, n_boot=n_boot, segments=False)
    tab = res.pivot(index='model', columns='test', values='HR@10')[['available', 'available-popular', 'all-recipes']]
    tab['average'] = tab.mean(axis=1)
    low = res[res['test'] == 'available'].set_index('model')
    tab['available low'], tab['available high'] = low['HR@10 low'], low['HR@10 high']
    return tab


val_tab = table(ev_val, scorers, 50)
log('validation (average HR@10 over the three tests):\n' + val_tab.round(3).to_string())
best_ranker = val_tab.loc[[n for n in scorers if n.startswith('ranker')], 'average'].idxmax()
chosen = val_tab['average'].idxmax()
test_tab = table(ev_test, {**popularity, **scorers}, 300)
log('test:\n' + test_tab.round(3).to_string())


def per_choice_hits(ev, f):
    sp = f(ev['Xp'])
    return np.mean([cl.hits(sp, P['grp'], f(P['Xn']))[0] for P in ev['protocols'].values()], axis=0)


# paired bootstrap over test users: best ranker minus classifier, average HR@10 over the three tests
h_rank = per_choice_hits(ev_test, scorers[best_ranker])
h_clf = per_choice_hits(ev_test, scorers['classifier (the robust choice model)'])
uniq, inv = np.unique(ev_test['pos']['u'].values, return_inverse=True)
d_user, n_user = np.bincount(inv, weights=h_rank - h_clf), np.bincount(inv)
rng = np.random.default_rng(0)
boots = [d_user[b].sum() / n_user[b].sum() for b in (rng.integers(0, len(uniq), len(uniq)) for _ in range(1000))]
diff = {'mean': float((h_rank - h_clf).mean()), 'low': float(np.percentile(boots, 2.5)), 'high': float(np.percentile(boots, 97.5))}
log('%s minus classifier: %+.4f [%+.4f, %+.4f]' % (best_ranker, diff['mean'], diff['low'], diff['high']))
del ev_val

# ---- the whole catalog: every recipe that existed that day and that the user never rated
E = C['E']
rated_by = E.groupby('u')['item'].agg(lambda s: set(s.tolist()))
full_models = {'popularity so far': popularity['popularity so far'],
               'classifier (the robust choice model)': scorers['classifier (the robust choice model)'],
               best_ranker: scorers[best_ranker]}
pos = ev_test['pos'].sample(frac=1, random_state=3).reset_index(drop=True)
rows, t_full = [], time.time()
for i, p in pos.iterrows():
    if i >= N_FULL or time.time() - t_full > 60 * FULL_MINUTES:
        break
    u, item, rank, day = int(p['u']), int(p['item']), int(p['rank']), int(p['day'])
    k = np.searchsorted(C['avail_sorted'], day, side='right')
    cand = C['avail_order'][:k]
    cand = cand[~np.isin(cand, list(rated_by[u] - {item}))]
    if item not in set(cand.tolist()):
        cand = np.r_[cand, item]
    n = len(cand)
    X = cl.choice_features(C, np.full(n, u), np.full(n, rank), np.full(n, day), cand)
    at = int(np.flatnonzero(cand == item)[0])
    row = {'u': u, 'candidates': n}
    for name, f in full_models.items():
        s = f(X)
        row[name] = int((s > s[at]).sum() + (s == s[at]).sum() - 1)     # 0 = first place; ties count against it
    rows.append(row)
    if i < 3 or i % 50 == 0:
        log('whole catalog: %d choices done (%.0fs), last had %d candidates' % (i + 1, time.time() - t_full, n))
full = pd.DataFrame(rows)
full_summary = {}
for name in full_models:
    rk = full[name].values
    full_summary[name] = {'HR@10': float((rk < 10).mean()), 'HR@100': float((rk < 100).mean()),
                          'HR@1000': float((rk < 1000).mean()), 'median rank': float(np.median(rk) + 1),
                          'median percentile': float(np.median(100 * (rk + 1) / full['candidates'].values))}
full_summary['random order'] = {'HR@10': float(np.mean(10 / full['candidates'])), 'HR@100': float(np.mean(np.minimum(1, 100 / full['candidates']))),
                                'HR@1000': float(np.mean(np.minimum(1, 1000 / full['candidates']))),
                                'median rank': float(np.median(full['candidates'] / 2)), 'median percentile': 50.0}
log('whole catalog, %d test choices (median %d candidates):\n%s' % (
    len(full), np.median(full['candidates']), pd.DataFrame(full_summary).T.round(3).to_string()))

json.dump({'validation': val_tab.reset_index().to_dict('records'), 'test': test_tab.reset_index().to_dict('records'),
           'best_ranker': best_ranker, 'chosen_on_validation': chosen, 'ranker_minus_classifier': diff,
           'full_catalog': full_summary, 'full_catalog_n': len(full),
           'full_catalog_median_candidates': float(np.median(full['candidates'])),
           'trees': {'classifier (the robust choice model)': int(models['classifier (the robust choice model)'].best_iteration + 1),
                     **n_trees}},
          open(os.path.join(RESULTS, 'exp_choice_rank.json'), 'w'), indent=1, default=float)
log('done')
