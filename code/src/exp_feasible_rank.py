# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A new preference term for the recommender: learn to rank WITHIN feasible sets, where the app is used.
The app's choice model was trained to tell a chosen recipe from random, popular or arbitrary recipes; in the app it ranks
only the recipes that pass the hard filter for one request, and those resemble each other. There it is no better than
popularity (exp_pref_feasible.py). Here the training examples are built the way the app is used:
  requests   as the evaluator builds them (taskx_requests): a later liked recipe of a user, its ingredients minus two as
             the pantry, a budget that covers the two, its time as the limit, half with a diet; the app's own hard
             filter gives the feasible set; negatives are the other feasible recipes
  features   the app's person features (from the recipes a person names), popularity and recency on the app's day, and
             each one's percentile WITHIN the feasible set. Left out: pantry use and cost (the pantry is built from the
             hidden recipe), and cooking time, steps and ingredient count (the time limit is set from the hidden recipe,
             which must have 4+ non-staple ingredients: a ranker could learn the construction, not the person)
  FR         LightGBM lambdarank on requests from the app's TRAINING users (no app model scores: they are in-sample there)
  FR+stack   LightGBM lambdarank on requests from VALIDATION users with the app's P(choose), P(like), popularity,
             similarity and FR's score (all out-of-sample there)
  check      a ranker on the left-out construction features only: how much the request construction can be gamed
Test: new requests from the app's TEST users (one per user, seed 101), every feasible recipe ranked; HR@10, HR@50 and
mean percentile of the hidden recipe; paired bootstrap over requests. Also the evaluator's 100 requests.
usage: python exp_feasible_rank.py"""
import ctypes, json, os, sys, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_llm_baseline as X
from taskx import taskx_requests
from dev_env import load_env
import pref_data
from pref_lab import make_split

WORK = os.path.join(HERE, '..', 'results', 'dev_work', 'feasible_rank')
OUT = os.path.join(HERE, '..', 'results', 'exp_feasible_rank.json')
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
N_NEG = 150
ARTIFACT = ['r_num7', 'd_num7', 'r_num8', 'd_num8', 'r_num9', 'd_num9']     # log minutes, steps, ingredients
SET_RANK = ['pop_log_count', 'pop_like_rate', 't_pop_past_log', 't_pop_30_log', 't_like_rate_past', 'sim_ing_like', 'sim_tag_like',
            'sim_ing_dis', 'sim_tag_dis', 'c_ing_like', 'c_tag_like', 'c_ing_last3', 'c_tag_last3', 'cf_like_rate', 'cf_n',
            'r_num0', 'r_num1', 'r_num2', 'r_num4', 't_recipe_age']

ra, B = X.load_app()
choice, like = B['choice_model'], B['like_model']

# ---------------------------------------------------------------- requests from the app's split
REQ = os.path.join(WORK, 'requests.json')
if os.path.exists(REQ):
    R = json.load(open(REQ))
else:
    ns = load_env()
    data, _ = pref_data.foodcom(ns, with_reviews=False)
    Rt = data['ratings']
    pool_plus = pd.concat([Rt.assign(rating=Rt['rating'].astype(float)), pref_data.hummus_interactions(ns, Rt)], ignore_index=True)
    S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)            # = S_app in the notebook
    assert len(B['recipe_name']) == S['n_items']
    is_tr = ~S['is_val'] & ~S['is_test']
    users = {'train': np.flatnonzero(is_tr), 'val': np.flatnonzero(S['is_val']), 'test': np.flatnonzero(S['is_test'])}
    log('app split users: %s' % {k: len(v) for k, v in users.items()})
    rng = np.random.default_rng(0)
    R = {}
    for name, seeds, n in [('train', (21, 22), 4000), ('val', (31, 32, 33), 10 ** 6), ('test', (101,), 1500)]:
        reqs, seen = [], set()
        for s in seeds:
            for q in taskx_requests(B, S['hist'], S['targ'], users[name], n=n, seed=s):
                if (q['user'], q['hidden']) not in seen:
                    seen.add((q['user'], q['hidden'])); reqs.append(q)
        R[name] = reqs
    json.dump(R, open(REQ, 'w'))
R['evaluator'] = json.load(open(os.path.join(X.OUT, 'requests.json')))
log('requests: %s' % {k: len(v) for k, v in R.items()})
rank_in = lambda v: pd.Series(v).rank(pct=True).values


def request_frame(q, sample=None, seed=0):
    """every feasible recipe of a request (or the hidden one + `sample` of the others), with all features"""
    got = {}
    res = ra.rank_recipes(B, q['pantry'], lambda c: got.setdefault('c', np.asarray(c)) * 0.0, budget=q['budget'],
                          diet=q['diet'], max_minutes=q['max_minutes'])
    if not res['feasible']:
        return None
    named = set(q['liked'] + q['disliked'])
    cand = np.array([int(r) for r in got['c'] if r not in named])
    if q['hidden'] not in set(cand.tolist()) or len(cand) < 20:
        return None
    Xf = ra.person_features(B, q['liked'], q['disliked'], cand)
    Xf['lc'] = np.log(np.clip(choice.predict_proba(Xf[choice.feature_cols_])[:, 1], 1e-6, 1))
    Xf['ll'] = np.log(np.clip(like.predict_proba(Xf[list(like.feature_names_in_)])[:, 1], 1e-6, 1))
    Xf['taste'] = Xf['sim_tag_like'] + Xf['sim_ing_like'] - 0.5 * (Xf['sim_tag_dis'] + Xf['sim_ing_dis'])
    for c in SET_RANK + ['lc', 'll', 'taste']:
        Xf['q_' + c] = rank_in(Xf[c].values)
    tw, ps = ra.PREF_TASTE_WEIGHT, ra.PREF_POPULARITY_SHARE
    Xf['app_mix'] = (1 - tw) * ((1 - ps) * rank_in(Xf['lc'] + Xf['ll']) + ps * rank_in(Xf['pop_log_count'])) + tw * Xf['q_taste']
    Xf['n_cand'] = len(cand)
    Xf['y'] = (cand == q['hidden']).astype(int)
    Xf['req'], Xf['user'] = q['id'] if 'gid' not in q else q['gid'], q['user']
    if sample is not None and len(cand) > sample + 1:
        rng = np.random.default_rng(seed)
        others = np.flatnonzero(Xf['y'].values == 0)
        keep = np.r_[np.flatnonzero(Xf['y'].values == 1), rng.choice(others, sample, replace=False)]
        Xf = Xf.iloc[np.sort(keep)]
    return Xf.reset_index(drop=True)


def build(name, sample):
    path = os.path.join(WORK, '%s.parquet' % name)
    if os.path.exists(path):
        return pd.read_parquet(path)
    frames, t = [], time.time()
    for i, q in enumerate(R[name]):
        q = dict(q, gid=i)
        f = request_frame(q, sample, seed=i)
        if f is not None:
            frames.append(f)
        if (i + 1) % 1000 == 0:
            log('  %s: %d requests, %d usable (%.0fs)' % (name, i + 1, len(frames), time.time() - t))
    D = pd.concat(frames, ignore_index=True)
    D.to_parquet(path)
    return D


TR = build('train', N_NEG)
VA = build('val', N_NEG)
log('training rows: train users %d (%d requests), val users %d (%d requests)' % (len(TR), TR['req'].nunique(), len(VA), VA['req'].nunique()))

base_feats = [c for c in list(choice.feature_cols_) + list(like.feature_names_in_) + list(B['time_today'].columns) if c not in ARTIFACT]
base_feats = list(dict.fromkeys(base_feats)) + ['q_' + c for c in SET_RANK]
STACK = ['q_lc', 'q_ll', 'q_taste', 'lc', 'll', 'app_mix', 'q_pop_log_count', 'q_t_pop_past_log', 'fr_score', 'q_fr']
LGB = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=16, lambdarank_truncation_level=30)


def fit_rank(D, feats, seed=0):
    """lambdarank; the tree count chosen by the held-out requests' mean percentile of the hidden recipe (15% of users)"""
    users = D['user'].unique()
    ho = set(np.random.default_rng(seed).choice(users, int(0.15 * len(users)), replace=False).tolist())
    m_ho = D['user'].isin(ho).values
    A, H = D[~m_ho].sort_values('req', kind='stable'), D[m_ho]
    m = lgb.LGBMRanker(n_estimators=800, random_state=seed, **LGB)
    m.fit(A[feats], A['y'], group=A.groupby('req', sort=False).size().values)
    best, best_n = None, None
    for n in (25, 50, 100, 200, 300, 400, 600, 800):
        s = m.predict(H[feats], num_iteration=n)
        pct = pd.DataFrame({'req': H['req'].values, 's': s, 'y': H['y'].values}).groupby('req').apply(
            lambda g: (g['s'] > g['s'][g['y'] == 1].iloc[0]).mean()).mean()
        if best is None or pct < best:
            best, best_n = pct, n
    log('  %d features: trees %d (held-out mean share ranked above the hidden recipe %.3f)' % (len(feats), best_n, best))
    m_all = lgb.LGBMRanker(n_estimators=best_n, random_state=seed, **LGB)
    D2 = D.sort_values('req', kind='stable')
    return m_all.fit(D2[feats], D2['y'], group=D2.groupby('req', sort=False).size().values), best_n


log('fitting FR on training users')
fr, fr_n = fit_rank(TR, base_feats)
art, _ = fit_rank(TR, ARTIFACT)
VA['fr_score'] = fr.predict(VA[base_feats])
VA['q_fr'] = VA.groupby('req')['fr_score'].rank(pct=True)
log('fitting FR+stack on validation users')
stk, stk_n = fit_rank(VA, STACK)
stk_nofr, _ = fit_rank(VA, [c for c in STACK if c not in ('fr_score', 'q_fr')])
gain = pd.Series(fr.booster_.feature_importance('gain'), index=base_feats).sort_values(ascending=False)
gain_s = pd.Series(stk.booster_.feature_importance('gain'), index=STACK).sort_values(ascending=False)


def evaluate(name):
    """every feasible recipe of each request; position of the hidden recipe under each term"""
    pos, t = [], time.time()
    for i, q in enumerate(R[name]):
        f = request_frame(dict(q, gid=i))
        if f is None:
            continue
        f['fr_score'] = fr.predict(f[base_feats])
        f['q_fr'] = rank_in(f['fr_score'].values)
        terms = {'app mix': f['app_mix'].values, 'popularity': f['pop_log_count'].values, 'P(choose)': f['lc'].values,
                 'FR (feasible-set ranker)': f['fr_score'].values, 'FR + stack': stk.predict(f[STACK]),
                 'stack without FR': stk_nofr.predict(f[[c for c in STACK if c not in ('fr_score', 'q_fr')]]),
                 'construction features only': art.predict(f[ARTIFACT])}
        h = int(np.flatnonzero(f['y'].values == 1)[0])
        row = {'req': i, 'user': q['user'], 'n': len(f)}
        for k, s in terms.items():
            row[k] = int((s > s[h]).sum() + ((s == s[h]) & (np.arange(len(s)) < h)).sum())
        pos.append(row)
        if (i + 1) % 500 == 0:
            log('  %s: %d requests scored (%.0fs)' % (name, i + 1, time.time() - t))
    return pd.DataFrame(pos)


res = dict(n_requests={k: len(v) for k, v in R.items()}, train_rows=len(TR), val_rows=len(VA), fr_trees=fr_n, stack_trees=stk_n,
           fr_top_gain=(gain / gain.sum()).head(15).round(4).to_dict(), stack_gain=(gain_s / gain_s.sum()).round(4).to_dict())
TERMS = ['app mix', 'popularity', 'P(choose)', 'FR (feasible-set ranker)', 'FR + stack', 'stack without FR', 'construction features only']
for name in ('test', 'evaluator'):
    P = evaluate(name)
    P.to_csv(os.path.join(WORK, 'positions_%s.csv' % name), index=False)
    out = {'requests': len(P), 'median_candidates': float(P['n'].median()), 'terms': {}}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(P), len(P)) for _ in range(2000)]
    for k in TERMS:
        h10 = (P[k] < 10).values.astype(float)
        r = {'HR@10': float(h10.mean()), 'HR@50': float((P[k] < 50).mean()), 'mean percentile': float((100 * (P[k] + 0.5) / P['n']).mean())}
        for ref in ('app mix', 'popularity'):
            d = h10 - (P[ref] < 10).values
            bs = [d[i].mean() for i in idx]
            r['HR@10 vs ' + ref] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out['terms'][k] = r
        log('%s %-28s HR@10 %.3f  HR@50 %.3f  pct %.1f  vs app %+.3f [%+.3f, %+.3f]  vs popularity %+.3f [%+.3f, %+.3f]' % (
            name, k, r['HR@10'], r['HR@50'], r['mean percentile'], *r['HR@10 vs app mix'], *r['HR@10 vs popularity']))
    res[name] = out
    json.dump(res, open(OUT, 'w'), indent=1, default=float)
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('FR top features: %s' % res['fr_top_gain'])
log('stack gain: %s' % res['stack_gain'])
log('done')
