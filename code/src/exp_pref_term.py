# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (improving the app's preference term). In the evaluator's taste test the app's preference term put
the hidden recipe in the top 10 of 100 less often (HR@10 0.40) than popularity alone (0.48), although the choice
model beats popularity clearly in the choice section. The term mixes the ranks of three signals (recipe_app.preference):
the learned P(choose) x P(like), popularity, and similarity to the named recipes. Here the mix is chosen on 1,000
validation requests (validation users of the app's split, written by exp_choice_rank.py; candidates drawn as in the
taste test), then scored once on the 100 test requests of the evaluator (the same candidates as ours.json).
usage: python exp_pref_term.py    (CPU, a few minutes; writes ../results/exp_pref_term.json)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import exp_llm_baseline as X
from taskx import TASKX_N_CAND

T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
OUT = X.OUT
ra, B = X.load_app()


def candidates(reqs, seed=7):
    """the hidden recipe among 99 random recipes the person never rated, drawn exactly as taskx_ours draws them"""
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


rank = lambda v: pd.Series(v).rank(pct=True).values


def signals(reqs, cands):
    """per request: the ranks of each signal among the 100 candidates, and the hidden recipe's position"""
    out = []
    choice, like = B['choice_model'], B['like_model']
    for q, cand in zip(reqs, cands):
        Xf = ra.person_features(B, q['liked'], q['disliked'], np.asarray(cand))
        pc = choice.predict_proba(Xf[choice.feature_cols_])[:, 1]
        pl = like.predict_proba(Xf[list(like.feature_names_in_)])[:, 1]
        p = ra.preference_parts(B, q['liked'], q['disliked'], cand)
        assert np.allclose(p['learned'], pc * pl)
        out.append({'learned': rank(pc * pl), 'choice': rank(pc), 'like': rank(pl), 'popularity': rank(p['popularity']),
                    'taste': rank(p['taste']), 'hidden': cand.index(q['hidden'])})
    return out


def hits(sig, f):
    """hit@10 per request, ordering the candidates as the evaluator does (stable sort of the score)"""
    return np.array([int(np.flatnonzero(np.argsort(-f(s), kind='stable') == s['hidden'])[0]) < 10 for s in sig], dtype=float)


def mix(tw, ps, learned='learned'):
    return lambda s: (1 - tw) * ((1 - ps) * s[learned] + ps * s['popularity']) + tw * s['taste']


val_reqs = json.load(open(os.path.join(OUT, 'val_requests.json')))
test_reqs = json.load(open(os.path.join(OUT, 'requests.json')))
test_cands = candidates(test_reqs)
ours_before = json.load(open(os.path.join(OUT, 'ours.json')))
assert [o['candidates'] for o in ours_before] == test_cands, 'test candidates differ from ours.json'
sig_val = signals(val_reqs, candidates(val_reqs))
log('validation signals: %d requests' % len(sig_val))

grid = []
for learned in ['learned', 'choice']:
    for tw in np.round(np.arange(0, 1.0001, 0.05), 2):
        for ps in np.round(np.arange(0, 1.0001, 0.1), 1):
            grid.append({'learned': learned, 'taste_weight': float(tw), 'popularity_share': float(ps),
                         'val HR@10': float(hits(sig_val, mix(tw, ps, learned)).mean())})
grid = pd.DataFrame(grid)
best = grid.sort_values('val HR@10', ascending=False, kind='stable').iloc[0]
log('best on validation: %s' % best.to_dict())
current = {'learned': 'learned', 'taste_weight': 0.5, 'popularity_share': 0.0}
alone = {'learned P(choose) x P(like) alone': lambda s: s['learned'], 'P(choose) alone': lambda s: s['choice'],
         'P(like) alone': lambda s: s['like'], 'popularity alone': lambda s: s['popularity'],
         'similarity to the named recipes alone': lambda s: s['taste'],
         'previous mix (taste 0.5, no popularity)': mix(0.5, 0.0),
         'chosen mix': mix(best['taste_weight'], best['popularity_share'], best['learned'])}

sig_test = signals(test_reqs, test_cands)
rows = []
for name, f in alone.items():
    rows.append({'preference term': name, 'validation HR@10': hits(sig_val, f).mean(), 'test HR@10': hits(sig_test, f).mean()})
table = pd.DataFrame(rows)
log('\n' + table.round(3).to_string(index=False))


def paired(a, b, sig, n_boot=2000, seed=0):
    d = hits(sig, a) - hits(sig, b)
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {'mean': float(d.mean()), 'low': float(np.percentile(bs, 2.5)), 'high': float(np.percentile(bs, 97.5))}


diffs = {'chosen minus popularity, test': paired(alone['chosen mix'], alone['popularity alone'], sig_test),
         'chosen minus previous, test': paired(alone['chosen mix'], alone['previous mix (taste 0.5, no popularity)'], sig_test),
         'chosen minus popularity, validation': paired(alone['chosen mix'], alone['popularity alone'], sig_val),
         'chosen minus previous, validation': paired(alone['chosen mix'], alone['previous mix (taste 0.5, no popularity)'], sig_val)}
for k, v in diffs.items():
    log('%-38s %+.3f [%+.3f, %+.3f]' % (k, v['mean'], v['low'], v['high']))
# how the validation score depends on the two weights (learned = P(choose) x P(like)), for the report
surface = grid[grid['learned'] == best['learned']].pivot(index='taste_weight', columns='popularity_share', values='val HR@10')
json.dump({'best': best.to_dict(), 'current': current, 'table': table.to_dict('records'), 'diffs': diffs,
           'n_val': len(val_reqs), 'n_test': len(test_reqs), 'grid': grid.to_dict('records')},
          open(os.path.join(HERE, '..', 'results', 'exp_pref_term.json'), 'w'), indent=1, default=float)
print(surface.round(3).to_string())
log('done')
