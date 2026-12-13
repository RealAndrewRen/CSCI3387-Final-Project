# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task C1 for the choice model (the robust classifier of the choice section, same context, features and tests):
1. Harder negatives: 3 more negatives per chosen recipe drawn from what was popular in the 30 days before the choice
   ("recent"), so the model has to separate the chosen recipe from what everyone was cooking then. Tested with the
   three tests, a fourth test whose 99 negatives are drawn the same way, and the whole catalog (the chosen recipe
   against every recipe that existed that day and the user never rated).
2. Seeds: the classifier with 3 different seeds for the negatives and XGBoost.
3. A later test period: trained only on choices before 2009-01-01, tested on test users' choices from then on, next
   to the usual model (trained on choices from every year).
usage: python exp_choice_c1.py   (loads the Milestone 2 environment; run alone; writes ../results/exp_choice_c1.json)"""
import json, os, time
os.environ.setdefault('OMP_NUM_THREADS', '8')
import numpy as np, pandas as pd
from dev_env import load_env
import pref_data
from pref_lab import make_split
import choice_lab as cl

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'exp_choice_c1.json')
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
FULL_MINUTES = float(os.environ.get('FULL_MINUTES', 25))
CUT = int(cl.to_day(np.array(['2009-01-01']))[0])
NEG = ('uniform', 'popular', 'any')

ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values))
del raw
ex_users = set(S['hist']['user'].unique())
pool = pool_plus[~pool_plus['user'].isin(ex_users)]
pday = cl.to_day(pool['date']); o = np.argsort(pday, kind='stable')
P_DAY, P_ITEM = pday[o], pool['item'].values[o].astype(int)
del pool, pday, o
log('context built')


def sample_recent(u, tday, n, rng, window=30):
    """n recipes per row drawn in proportion to how often they were rated in the `window` days before the day"""
    u = np.repeat(np.asarray(u), n); tday = np.repeat(np.asarray(tday), n)
    lo, hi = np.searchsorted(P_DAY, tday - window), np.searchsorted(P_DAY, tday)
    r = np.where(hi > lo, P_ITEM[np.minimum(lo + (rng.random(len(u)) * (hi - lo)).astype(int), len(P_ITEM) - 1)], -1)
    k = np.maximum(np.searchsorted(C['avail_sorted'], tday, side='right'), 1)
    none = r < 0
    r[none] = C['avail_order'][(rng.random(none.sum()) * k[none]).astype(int)]
    keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(u.tolist(), r.tolist())), bool, len(u))
    return u[keep], r[keep], tday[keep], keep


def add_recent(TR, n=3, seed=0):
    T = cl.targets(C)
    trP = T[~S['is_test'][T['u'].values]]
    nu, nr, nd, keep = sample_recent(trP['u'].values, trP['day'].values, n, np.random.default_rng(100 + seed))
    k = np.repeat(trP['rank'].values, n)[keep]
    X = cl.choice_features(C, nu, k, nd, nr)
    return {'X': pd.concat([TR['X'], X], ignore_index=True), 'y': np.r_[TR['y'], np.zeros(len(nu), int)],
            'kind': np.r_[TR['kind'], np.full(len(nu), 'recent')], 'val': np.r_[TR['val'], S['is_val'][nu]],
            'day': np.r_[TR['day'], nd]}


def eval_set(mask_users, n_pos, seed, min_day=None, with_recent=True):
    """cl.eval_sets, optionally only choices from min_day on, plus a 'recent-popular' test"""
    T = cl.targets(C)
    pos = T[mask_users[T['u'].values]]
    if min_day is not None:
        pos = pos[pos['day'].values >= min_day]
    pos = pos.sample(min(n_pos, len(pos)), random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ev = {'pos': pos, 'Xp': cl.choice_features(C, pos['u'].values, pos['rank'].values, pos['day'].values, pos['item'].values),
          'protocols': {}}
    for proto in ['available', 'available-popular', 'all-recipes'] + (['recent-popular'] if with_recent else []):
        if proto == 'all-recipes':
            u = np.repeat(pos['u'].values, 99); r = rng.integers(0, C['n_items'], len(u)); d = np.repeat(pos['day'].values, 99)
            keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(u.tolist(), r.tolist())), bool, len(u))
            u, r, d = u[keep], r[keep], d[keep]
        elif proto == 'recent-popular':
            u, r, d, keep = sample_recent(pos['u'].values, pos['day'].values, 99, rng)
        else:
            u, r, d, keep = cl.sample_negatives_at(C, pos['u'].values, pos['day'].values, 99, rng,
                                                   'uniform' if proto == 'available' else 'popular')
        ev['protocols'][proto] = {'grp': np.repeat(np.arange(len(pos)), 99)[keep],
                                  'Xn': cl.choice_features(C, u, np.repeat(pos['rank'].values, 99)[keep], d, r)}
    return ev


def hr_table(ev, scorers):
    rows = []
    for name, f in scorers.items():
        sp = f(ev['Xp'])
        row = {'model': name}
        for proto, P in ev['protocols'].items():
            row[proto] = float(cl.hits(sp, P['grp'], f(P['Xn']))[0].mean())
        row['average of the usual three'] = float(np.mean([row[p] for p in ['available', 'available-popular', 'all-recipes']]))
        rows.append(row)
    return pd.DataFrame(rows)


res = {}
TR = cl.training_rows(C, 3, 3, 2, seed=0)
TR['day'] = cl.targets(C)['day'].values[~S['is_test'][cl.targets(C)['u'].values]][TR['grp']]
honest = [c for c in TR['X'].columns if c not in cl.LATER_DATA]
TRr = add_recent(TR)
log('training rows: %d, with recent negatives %d' % (len(TR['y']), len(TRr['y'])))
m0 = cl.fit_choice(TR, honest, NEG)
m1 = cl.fit_choice(TRr, honest, NEG + ('recent',))
pop = {'popularity so far': lambda X: X['t_pop_past_log'].values, 'popularity, last 30 days': lambda X: X['t_pop_30_log'].values}
sc = {'robust classifier (as in the notebook)': cl.model_scorer(m0), '+ recent-popular negatives': cl.model_scorer(m1), **pop}
ev_val = eval_set(S['is_val'], 3000, 2)
ev_test = eval_set(S['is_test'], 8000, 1)
res['negatives'] = {'validation': hr_table(ev_val, sc).to_dict('records'), 'test': hr_table(ev_test, sc).to_dict('records')}
log('recent negatives, test:\n' + hr_table(ev_test, sc).round(3).to_string(index=False))
json.dump(res, open(OUT, 'w'), indent=1, default=float)

# seeds
seed_rows = []
for seed in [0, 1, 2]:
    TRs = TR if seed == 0 else cl.training_rows(C, 3, 3, 2, seed=seed)
    m = m0 if seed == 0 else cl.fit_choice(TRs, honest, NEG, seed=seed)
    t = hr_table(ev_test, {'s': cl.model_scorer(m)}).iloc[0].to_dict()
    t['seed'] = seed
    seed_rows.append(t)
    if seed:
        del TRs
    log('seed %d: average HR@10 %.4f' % (seed, t['average of the usual three']))
res['seeds'] = seed_rows
json.dump(res, open(OUT, 'w'), indent=1, default=float)

# a later test period
early = TR['day'] < CUT
TRe = {k: (v[early] if not isinstance(v, pd.DataFrame) else v.loc[early].reset_index(drop=True)) for k, v in TR.items()}
m_early = cl.fit_choice(TRe, honest, NEG)
ev_late = eval_set(S['is_test'], 8000, 4, min_day=CUT, with_recent=False)
late_sc = {'trained on every year (as in the notebook)': cl.model_scorer(m0), 'trained before 2009 only': cl.model_scorer(m_early),
           'popularity so far': pop['popularity so far']}
res['later_period'] = {'cut': '2009-01-01', 'train_rows_before': int(early.sum()), 'train_rows_all': int(len(early)),
                       'test_choices_after': int(len(ev_late['pos'])),
                       'after_cut': hr_table(ev_late, late_sc).to_dict('records')}
log('later period (test choices from 2009 on):\n' + hr_table(ev_late, late_sc).round(3).to_string(index=False))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
del TRe, ev_val, ev_late

# the whole catalog for the two classifiers and popularity
E = C['E']
rated_by = E.groupby('u')['item'].agg(lambda s: set(s.tolist()))
full_models = {**pop, 'robust classifier (as in the notebook)': sc['robust classifier (as in the notebook)'],
               '+ recent-popular negatives': sc['+ recent-popular negatives']}
pos = ev_test['pos'].sample(frac=1, random_state=3).reset_index(drop=True)
rows, t_full = [], time.time()
for i, p in pos.iterrows():
    if time.time() - t_full > 60 * FULL_MINUTES:
        break
    u, item, rank, day = int(p['u']), int(p['item']), int(p['rank']), int(p['day'])
    k = np.searchsorted(C['avail_sorted'], day, side='right')
    cand = C['avail_order'][:k]
    cand = cand[~np.isin(cand, list(rated_by[u] - {item}))]
    if item not in set(cand.tolist()):
        cand = np.r_[cand, item]
    X = cl.choice_features(C, np.full(len(cand), u), np.full(len(cand), rank), np.full(len(cand), day), cand)
    at = int(np.flatnonzero(cand == item)[0])
    row = {'candidates': len(cand)}
    for name, f in full_models.items():
        s = f(X)
        row[name] = int((s > s[at]).sum() + (s == s[at]).sum() - 1)
    rows.append(row)
full = pd.DataFrame(rows)
res['full_catalog_n'] = len(full)
res['full_catalog'] = {name: {'HR@10': float((full[name] < 10).mean()), 'HR@100': float((full[name] < 100).mean()),
                              'HR@1000': float((full[name] < 1000).mean()),
                              'median percentile': float(np.median(100 * (full[name] + 1) / full['candidates']))}
                       for name in full_models}
log('whole catalog (%d choices):\n%s' % (len(full), pd.DataFrame(res['full_catalog']).T.round(3).to_string()))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
