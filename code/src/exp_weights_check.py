# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Before the app takes the weights learned on Reddit requests (reddit_eval.py): do they hurt people WITH a history?
Reddit posters name no recipes they liked, so the preference term there was popularity only. Here, for test users of the
app's split, one request is built around a recipe they liked and one around a recipe they disliked (as the
evaluator builds them: its ingredients minus two, a budget for the two, its time). Both requests are built the same way,
so the construction cancels out when the two are compared: the share of users whose liked recipe ranks above their
disliked one (ties count half), and how often the liked recipe is in the top 5. Bootstrap over users.
It also writes the Reddit requests in the form the notebook embeds (no post text, no usernames).
usage: python exp_weights_check.py"""
import base64, gzip, json, math, os, sys, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_llm_baseline as X
from dev_env import load_env
import pref_data
from pref_lab import make_split

RD = os.path.join(HERE, '..', 'data_external', 'reddit')
OUT = os.path.join(HERE, '..', 'results', 'exp_weights_check.json')
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ra, B = X.load_app()

# the Reddit requests, minimal: split, date, ingredients, suggested dishes (with counts), limits
reqs = json.load(open(os.path.join(RD, 'requests_parsed.json'), encoding='utf-8'))
mini = [{'s': q['split'][:2], 't': int(q['t']), 'i': q['ingredients'], 'd': q['dishes'], 'b': q['budget'], 'm': q['max_minutes'],
         'diet': q['diet']} for q in reqs]
blob = base64.b64encode(gzip.compress(json.dumps(mini, separators=(',', ':')).encode('utf-8'), 9)).decode('ascii')
open(os.path.join(RD, 'reddit_requests_min.b64'), 'w').write(blob)
log('%d Reddit requests -> %d characters of base64 for the notebook' % (len(mini), len(blob)))
train = [{'ingredients': q['i'], 'dishes': q['d']} for q in mini if q['s'] == 'tr']
B['dish_model'] = ra.build_dish_model(train, B['recipe_name'])
log('dish model: %d dishes, %d ingredients, %.0f%% of recipes name one' % (
    len(B['dish_model']['dishes']), len(B['dish_model']['ingredients']), 100 * (B['dish_model']['recipe_dish'].getnnz(axis=1) > 0).mean()))

WEIGHTS = {
    'current (pref 1, kitchen 1, cost 0.5, dish 0)': dict(preference=1, pantry=1, expiring=1, cost=0.5, others=0.5, dish=0),
    'learned on Reddit (pref 0.5, kitchen 2, cost 0.25, dish 1)': dict(preference=0.5, pantry=2, expiring=1, cost=0.25, others=0.5, dish=1),
    'Reddit weights, preference kept at 1': dict(preference=1, pantry=2, expiring=1, cost=0.25, others=0.5, dish=1),
    'Reddit weights, preference 2': dict(preference=2, pantry=2, expiring=1, cost=0.25, others=0.5, dish=1),
    'no preference term (pref 0)': dict(preference=0, pantry=1, expiring=1, cost=0.5, others=0.5, dish=0)}

# 1. the same weights on the Reddit test requests through the app's own code (should match reddit_eval.py)
def hit_names(dishes):
    import re
    pats = [re.compile(r'\b%ss?\b' % re.escape(d[:-1] if d.endswith('s') else d)) for d in dishes]
    return lambda r: any(p.search(' '.join(ra._words(B['recipe_name'][r]))) for p in pats)


reddit = {}
test = [q for q in mini if q['s'] == 'te']
for q in test:
    res = ra.rank_recipes(B, {g: None for g in q['i']}, lambda c: pd.Series(np.log1p(B['S']['pop_count'][np.asarray(c)])).rank(pct=True).values,
                          budget=q['b'], diet=q['diet'], max_minutes=q['m'])
    if not res['feasible']:
        continue
    cand, P = res['recipes'], res['parts']
    hit = np.array([hit_names(q['d'])(r) for r in cand])
    if not hit.any():
        continue
    for k, w in WEIGHTS.items():
        s = sum(w[p] * P[p].values * ra.SIGNS[i] for i, p in enumerate(ra.PARTS))
        reddit.setdefault(k, []).append(float(hit[np.argsort(-s, kind='stable')[:10]].any()))
log('Reddit test requests through the app: %d' % len(reddit[next(iter(WEIGHTS))]))
for k, v in reddit.items():
    log('  Reddit DishHit@10 (any dish) %-58s %.3f' % (k, np.mean(v)))

# 2. people with a history: liked vs disliked recipe of the same user
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
Rt = data['ratings']
pool_plus = pd.concat([Rt.assign(rating=Rt['rating'].astype(float)), pref_data.hummus_interactions(ns, Rt)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
I01, staple = B['ingredients_01'], B['is_staple']
rng = np.random.default_rng(3)


def request_for(r):
    own = [j for j in I01.indices[I01.indptr[r]:I01.indptr[r + 1]] if not staple[j]]
    if len(own) < 4:
        return None
    drop = set(rng.choice(own, 2, replace=False).tolist())
    keep = [j for j in own if j not in drop]
    soon = set(rng.choice(keep, min(2, len(keep)), replace=False).tolist())
    return {str(B['col_name'][j]): (int(rng.integers(1, 4)) if j in soon else None) for j in keep}, \
        float(max(1, math.ceil(B['col_price'][list(drop)].sum()))), int(max(15, 15 * math.ceil(B['minutes'][r] / 15)))


def positions(liked, disliked, r):
    q = request_for(r)
    if q is None:
        return None
    pantry, budget, minutes = q
    res = ra.rank_recipes(B, pantry, lambda c: ra.preference(B, liked, disliked, c), budget=budget, max_minutes=minutes)
    if not res['feasible']:
        return None
    keep = np.array([c not in set(liked + disliked) for c in res['recipes']])
    cand, P = res['recipes'][keep], res['parts'][keep].reset_index(drop=True)
    if r not in set(cand.tolist()):
        return None
    h = int(np.flatnonzero(cand == r)[0])
    out = {}
    for k, w in WEIGHTS.items():
        s = sum(w[p] * P[p].values * ra.SIGNS[i] for i, p in enumerate(ra.PARTS))
        out[k] = int((s > s[h]).sum() + ((s == s[h]) & (np.arange(len(s)) < h)).sum())
    return out


H, T = S['hist'], S['targ']
rows = []
for u in rng.permutation(np.flatnonzero(S['is_test'])):
    h = H[H['u'] == u]
    liked, disliked = h['item'][h['y'] == 1].tolist(), h['item'][h['y'] != 1].tolist()
    t = T[T['u'] == u]
    lk, dk = t['item'][t['y'] == 1].values, t['item'][t['y'] != 1].values
    if len(liked) < 2 or not len(lk) or not len(dk):
        continue
    pl = positions([int(x) for x in liked], [int(x) for x in disliked], int(rng.choice(lk)))
    pd_ = positions([int(x) for x in liked], [int(x) for x in disliked], int(rng.choice(dk)))
    if pl is None or pd_ is None:
        continue
    rows.append({'user': int(u), **{('L', k): v for k, v in pl.items()}, **{('D', k): v for k, v in pd_.items()}})
    if len(rows) % 100 == 0:
        log('  %d users' % len(rows))
    if len(rows) >= 500:
        break
R = pd.DataFrame(rows)
res = {'reddit_dishhit10_any': {k: float(np.mean(v)) for k, v in reddit.items()}, 'n_users': len(R), 'history': {}}
idx = [rng.integers(0, len(R), len(R)) for _ in range(2000)]
base = None
for k in WEIGHTS:
    L, D = R[('L', k)].values, R[('D', k)].values
    win = (L < D) + 0.5 * (L == D)
    if base is None:
        base = win
    d = win - base
    bs = [d[i].mean() for i in idx]
    res['history'][k] = {'liked above disliked': float(win.mean()), 'liked in top 5': float((L < 5).mean()),
                         'disliked in top 5': float((D < 5).mean()), 'vs current': [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    log('%-58s liked above disliked %.3f (vs current %+.3f [%+.3f, %+.3f]); liked in top 5 %.2f, disliked %.2f' % (
        k, win.mean(), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (L < 5).mean(), (D < 5).mean()))
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
