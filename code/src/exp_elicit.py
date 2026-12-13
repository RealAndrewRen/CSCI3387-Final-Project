# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task C3 (which recipes should the app ask a new person about?), offline, after Rashid et al. (2002): of the up to 10
recipes a validation person named, keep only k chosen by a strategy (as if the app had asked about those), and rerun
the taste test (the hidden recipe among 99 random ones) with the app's preference term on that shorter profile.
Strategies: random; most popular; popular and divisive (log popularity x entropy of the like rate, Rashid's
"log pop x entropy"); most divisive (entropy alone). usage: python exp_elicit.py  (CPU; writes ../results/exp_elicit.json)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import exp_llm_baseline as X
from taskx import TASKX_N_CAND

T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ra, B = X.load_app()
OUT = os.path.join(HERE, '..', 'results', 'exp_elicit.json')
S = B['S']
p_like = (S['pop_liked'] + 10 * S['prior']) / (S.get('pop_rated', S['pop_count']) + 10)
ent = -(p_like * np.log(p_like) + (1 - p_like) * np.log(1 - p_like))
logpop = np.log1p(S['pop_count'])
STRAT = {'random': None, 'most popular': logpop, 'popular and divisive (log pop x entropy)': logpop * ent,
         'most divisive (entropy)': ent}


def candidates(reqs, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for q in reqs:
        seen = set(q['liked'] + q['disliked'] + [q['hidden']])
        others = []
        while len(others) < TASKX_N_CAND - 1:
            r = int(rng.integers(len(B['recipe_name'])))
            if r not in seen and r not in others:
                others.append(r)
        out.append([int(r) for r in rng.permutation([q['hidden']] + others)])
    return out


def hit(q, cand, liked, disliked):
    if not liked:                                   # the app needs one liked recipe; with none, popularity decides
        s = np.log1p(S['pop_count'][np.asarray(cand)])
    else:
        s = ra.preference(B, liked, disliked, np.asarray(cand))
    return int(np.flatnonzero(np.argsort(-s, kind='stable') == cand.index(q['hidden']))[0]) < 10


res = {}
for split, fname in [('validation', 'val_requests.json'), ('test', 'requests.json')]:
    reqs = json.load(open(os.path.join(X.OUT, fname)))
    cands = candidates(reqs)
    rows = []
    for k in [3, 5]:
        for name, score in STRAT.items():
            rng = np.random.default_rng(0)
            h = []
            for q, cand in zip(reqs, cands):
                named = q['liked'] + q['disliked']
                if len(named) <= k:
                    continue
                pick = (list(rng.choice(named, k, replace=False)) if score is None else
                        [named[i] for i in np.argsort(-score[np.asarray(named)], kind='stable')[:k]])
                h.append(hit(q, cand, [r for r in pick if r in q['liked']], [r for r in pick if r in q['disliked']]))
            rows.append({'k': k, 'strategy': name, 'requests': len(h), 'HR@10': float(np.mean(h))})
            log('%s k=%d %-42s HR@10 %.3f (%d requests)' % (split, k, name, np.mean(h), len(h)))
        full = [hit(q, c, q['liked'], q['disliked']) for q, c in zip(reqs, cands) if len(q['liked'] + q['disliked']) > k]
        rows.append({'k': k, 'strategy': 'every named recipe (up to 10)', 'requests': len(full), 'HR@10': float(np.mean(full))})
        log('%s k=%d every named recipe: HR@10 %.3f' % (split, k, np.mean(full)))
    res[split] = rows
    json.dump(res, open(OUT, 'w'), indent=1)
log('done')
