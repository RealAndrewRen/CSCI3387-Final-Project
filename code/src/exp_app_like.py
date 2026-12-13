# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Can the XGBoost improvements help the app's recommendations? The app's like model (more_cells.py: pref_lab's like
model on the app's split, Food.com + HUMMUS) is retrained with the improvements that make sense for a new person, who
only names recipes: the recipe's mean stars and their spread among pool users (the user-level ones are fixed by the
5-star likes and 2-star dislikes). Scored on the split's test users (liked vs disliked), and in the app's taste test
(1,000 validation and 100 test requests; the hidden recipe among 99 random ones, the app's mix of the preference term).
usage: python exp_app_like.py   (writes ../results/exp_app_like.json)"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_validate import wait_for_ram, user_auc

OUT = os.path.join(HERE, '..', 'results', 'exp_app_like.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
wait_for_ram(6)
from dev_env import load_env
import pref_data
from pref_lab import make_split, pair_features, fit_xgb
import exp_llm_baseline as XL
from taskx import TASKX_N_CAND

ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
pool = pool_plus[~pool_plus['user'].isin(set(S['hist']['user'].unique())) & pool_plus['rating'].notna()]
n = S['n_items']
c = np.bincount(pool['item'], minlength=n).astype(float)
s1, s2 = np.bincount(pool['item'], pool['rating'], minlength=n), np.bincount(pool['item'], pool['rating'] ** 2, minlength=n)
gm = pool['rating'].mean()
ITEM = {'r_mean_stars': ((s1 + 5 * gm) / (c + 5)).astype(np.float32),
        'r_std_stars': np.where(c > 1, np.sqrt(np.clip(s2 / np.maximum(c, 1) - (s1 / np.maximum(c, 1)) ** 2, 0, None)), np.nan).astype(np.float32)}
T = S['targ'].reset_index(drop=True)
te, va = S['is_test'][T['u'].values], S['is_val'][T['u'].values]
y, u, r = T['y'].values, T['u'].values, T['item'].values
base = pair_features(S, u, r, use_reviews=False).reset_index(drop=True)
full = base.assign(**{k: v[r] for k, v in ITEM.items()})
m_base, m_new = fit_xgb(base[~te], y[~te], va[~te]), fit_xgb(full[~te], y[~te], va[~te])
p_base, p_new = m_base.predict_proba(base[te])[:, 1], m_new.predict_proba(full[te])[:, 1]
res = {'like_model': {'base': {'pooled_auc': float(roc_auc_score(y[te], p_base)), 'per_user_auc': user_auc(u[te], y[te], p_base)},
                      'new': {'pooled_auc': float(roc_auc_score(y[te], p_new)), 'per_user_auc': user_auc(u[te], y[te], p_new)}}}
log('like model on test users:', json.dumps(res['like_model']))

ra, B = XL.load_app()
same = np.allclose(B['like_model'].predict_proba(base.iloc[:2000][list(B['like_model'].feature_names_in_)])[:, 1],
                   m_base.predict_proba(base.iloc[:2000])[:, 1], atol=1e-6)
log('retrained base model equals the saved app model:', same)
res['base_equals_saved'] = bool(same)
orig_pf = ra.person_features


def pf_new(B_, liked, disliked, cand):
    X = orig_pf(B_, liked, disliked, cand)
    cand = np.asarray(cand)
    for k, v in ITEM.items():
        X[k] = v[cand]
    return X


def candidates(reqs, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for q in reqs:
        seen = set(q['liked'] + q['disliked'] + [q['hidden']])
        others = []
        while len(others) < TASKX_N_CAND - 1:
            x = int(rng.integers(len(B['recipe_name'])))
            if x not in seen and x not in others:
                others.append(x)
        out.append([int(x) for x in rng.permutation([q['hidden']] + others)])
    return out


def taste(reqs, cands):
    hits = []
    for q, cand in zip(reqs, cands):
        s = ra.preference(B, q['liked'], q['disliked'], np.asarray(cand))
        hits.append(int(np.flatnonzero(np.argsort(-s, kind='stable') == cand.index(q['hidden']))[0]) < 10)
    return np.array(hits, float)


saved = B['like_model']
for split, f in [('validation', 'val_requests.json'), ('test', 'requests.json')]:
    reqs = json.load(open(os.path.join(XL.OUT, f)))
    cands = candidates(reqs)
    ra.person_features, B['like_model'] = orig_pf, saved
    h0 = taste(reqs, cands)
    ra.person_features, B['like_model'] = pf_new, m_new
    h1 = taste(reqs, cands)
    d = h1 - h0
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    res[split] = {'app': float(h0.mean()), 'app_new_like_model': float(h1.mean()), 'diff': float(d.mean()),
                  'diff_ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n': len(reqs)}
    log(split, json.dumps(res[split]))
ra.person_features, B['like_model'] = orig_pf, saved
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
