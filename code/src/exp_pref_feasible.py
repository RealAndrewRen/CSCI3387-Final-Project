# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task C1 (two parts) for the app's preference term:
1. Choose the mix where it is used: the hidden recipe ranked among the request's FEASIBLE recipes (the up to 3,000 the
   recommender scores), not among 99 random recipes as in the taste test. The pantry, budget and time of a request
   come from the hidden recipe, so the feasible recipes resemble it: a harder test for the preference term alone.
2. Weighting the two models: P(choose) was trained against sampled negatives, so it is not a probability of anything
   absolute and cannot be calibrated as one. Instead validation chooses the exponent a of
   P(choose)^a x P(like)^(1-a) (a = 0.5 orders like the plain product the app uses).
Both are chosen on the 1,000 validation requests and tested once on the evaluator's 100 test requests, in both
candidate sets. usage: python exp_pref_feasible.py   (CPU; writes ../results/exp_pref_feasible.json)"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import exp_llm_baseline as X
from taskx import TASKX_N_CAND


def candidates(reqs, seed=7):
    """the hidden recipe among 99 random recipes the person never rated (as exp_pref_term and taskx_ours draw them)"""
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


T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ra, B = X.load_app()
OUT = os.path.join(HERE, '..', 'results', 'exp_pref_feasible.json')
rank = lambda v: pd.Series(v).rank(pct=True).values


def feasible_cands(q):
    got = {}
    res = ra.rank_recipes(B, q['pantry'], lambda c: got.setdefault('c', np.asarray(c)) * 0.0, budget=q['budget'],
                          diet=q['diet'], max_minutes=q['max_minutes'])
    if not res['feasible']:
        return None
    c = [int(r) for r in got['c'] if r not in set(q['liked'] + q['disliked'])]
    return c if q['hidden'] in c else None


def signals(reqs, cands):
    out = []
    choice, like = B['choice_model'], B['like_model']
    for q, cand in zip(reqs, cands):
        if cand is None:
            out.append(None); continue
        Xf = ra.person_features(B, q['liked'], q['disliked'], np.asarray(cand))
        pc = np.clip(choice.predict_proba(Xf[choice.feature_cols_])[:, 1], 1e-6, 1)
        pl = np.clip(like.predict_proba(Xf[list(like.feature_names_in_)])[:, 1], 1e-6, 1)
        p = ra.preference_parts(B, q['liked'], q['disliked'], cand)
        lc, ll = np.log(pc), np.log(pl)
        out.append({'lc': lc, 'll': ll, 'R': np.vstack([rank(a * lc + (1 - a) * ll) for a in A_GRID]),
                    'popularity': rank(p['popularity']), 'taste': rank(p['taste']), 'hidden': cand.index(q['hidden']), 'n': len(cand)})
    return [s for s in out if s is not None]


A_GRID = np.round(np.arange(0, 1.0001, 0.1), 1)


def positions(F, h):
    """position of candidate h in a stable descending sort of each row of F (as np.argsort(-f, kind='stable'))"""
    fh = F[:, h][:, None]
    return (F > fh).sum(1) + ((F == fh) & (np.arange(F.shape[1]) < h)).sum(1)


def grid_scores(sig, ai, tw, ps):
    """HR@10, HR@50 and mean percentile of every grid point (arrays ai, tw, ps) over the requests"""
    h10, h50, pct = np.zeros(len(ai)), np.zeros(len(ai)), np.zeros(len(ai))
    for s in sig:
        F = (1 - tw)[:, None] * ((1 - ps)[:, None] * s['R'][ai] + ps[:, None] * s['popularity'][None]) + tw[:, None] * s['taste'][None]
        pos = positions(F, s['hidden'])
        h10 += pos < 10; h50 += pos < 50; pct += 100 * (pos + 0.5) / s['n']
    return h10 / len(sig), h50 / len(sig), pct / len(sig)


def mix(a, tw, ps):
    ai = int(np.flatnonzero(np.isclose(A_GRID, a))[0])
    return lambda s: (1 - tw) * ((1 - ps) * s['R'][ai] + ps * s['popularity']) + tw * s['taste']


def score(sig, f):
    pos = np.array([positions(f(s)[None], s['hidden'])[0] for s in sig])
    n = np.array([s['n'] for s in sig])
    return {'HR@10': float((pos < 10).mean()), 'HR@50': float((pos < 50).mean()),
            'mean percentile': float(np.mean(100 * (pos + 0.5) / n))}


val_reqs = json.load(open(os.path.join(X.OUT, 'val_requests.json')))
test_reqs = json.load(open(os.path.join(X.OUT, 'requests.json')))
res = {}
for setting in ['feasible', 'random 99']:
    t = time.time()
    if setting == 'feasible':
        vc, tc = [feasible_cands(q) for q in val_reqs], [feasible_cands(q) for q in test_reqs]
    else:
        vc, tc = candidates(val_reqs), candidates(test_reqs)
    sv, st = signals(val_reqs, vc), signals(test_reqs, tc)
    log('%s: %d validation and %d test requests usable (median %d candidates), %.0fs' % (
        setting, len(sv), len(st), np.median([s['n'] for s in sv]), time.time() - t))
    G = np.array([(i, tw, ps) for i in range(len(A_GRID)) for tw in np.round(np.arange(0, 1.0001, 0.05), 2)
                  for ps in np.round(np.arange(0, 1.0001, 0.1), 1)])
    ai, tws, pss = G[:, 0].astype(int), G[:, 1], G[:, 2]
    h10, h50, pct = grid_scores(sv, ai, tws, pss)
    grid = pd.DataFrame({'a': A_GRID[ai], 'taste_weight': tws, 'popularity_share': pss, 'HR@10': h10, 'HR@50': h50,
                         'mean percentile': pct})
    assert abs(score(sv, mix(0.5, 0.05, 0.1))['HR@10'] - grid[(grid['a'] == 0.5) & np.isclose(grid['taste_weight'], 0.05)
                                                         & np.isclose(grid['popularity_share'], 0.1)]['HR@10'].iloc[0]) < 1e-9
    log('grid of %d settings done' % len(grid))
    best = grid.sort_values(['HR@10', 'mean percentile'], ascending=[False, True], kind='stable').iloc[0]
    best_prod = grid[grid['a'] == 0.5].sort_values(['HR@10', 'mean percentile'], ascending=[False, True], kind='stable').iloc[0]
    terms = {'current app mix (a 0.5, taste 0.05, popularity 0.1)': mix(0.5, 0.05, 0.1),
             'best plain product (a 0.5) here: taste %.2f, popularity %.1f' % (best_prod['taste_weight'], best_prod['popularity_share']):
                 mix(0.5, best_prod['taste_weight'], best_prod['popularity_share']),
             'best overall here: a %.1f, taste %.2f, popularity %.1f' % (best['a'], best['taste_weight'], best['popularity_share']):
                 mix(best['a'], best['taste_weight'], best['popularity_share']),
             'popularity alone': lambda s: s['popularity'], 'similarity alone': lambda s: s['taste'],
             'P(choose) alone': lambda s: s['lc'], 'P(like) alone': lambda s: s['ll']}
    table = [dict(term=k, **{'val ' + m: v for m, v in score(sv, f).items()}, **{'test ' + m: v for m, v in score(st, f).items()})
             for k, f in terms.items()]
    log('\n' + pd.DataFrame(table).round(3).to_string(index=False))

    # is the validation choice real? 2-fold: choose on one half of the validation requests, score on the other half
    hv = lambda sig, f: np.array([positions(f(s)[None], s['hidden'])[0] < 10 for s in sig], float)
    fold = np.random.default_rng(0).permutation(len(sv)) % 2
    chosen_h, current_h = np.zeros(len(sv)), np.zeros(len(sv))
    for k in (0, 1):
        tr = [s for s, f in zip(sv, fold) if f != k]; ho = [s for s, f in zip(sv, fold) if f == k]
        g10, _, gp = grid_scores(tr, ai, tws, pss)
        j = np.lexsort((gp, -g10))[0]
        chosen_h[fold == k] = hv(ho, mix(A_GRID[ai[j]], tws[j], pss[j]))
        current_h[fold == k] = hv(ho, mix(0.5, 0.05, 0.1))
    rng = np.random.default_rng(1)
    d = chosen_h - current_h
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    dt = hv(st, mix(best['a'], best['taste_weight'], best['popularity_share'])) - hv(st, mix(0.5, 0.05, 0.1))
    bt = [dt[rng.integers(0, len(dt), len(dt))].mean() for _ in range(2000)]
    cv = dict(chosen=float(chosen_h.mean()), current=float(current_h.mean()), diff=float(d.mean()),
              diff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              test_diff=float(dt.mean()), test_diff_ci=[float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))])
    log('2-fold on validation: chosen %.3f vs current %.3f, diff %+.3f %s; test diff %+.3f %s' % (
        cv['chosen'], cv['current'], cv['diff'], np.round(cv['diff_ci'], 3), cv['test_diff'], np.round(cv['test_diff_ci'], 3)))
    res[setting] = dict(n_val=len(sv), n_test=len(st), median_candidates=float(np.median([s['n'] for s in sv])),
                        best=best.to_dict(), best_product=best_prod.to_dict(), table=table, cv=cv)
    json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
