# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""The recommender, learned and tested on requests that do NOT give the answer away (follows exp_feasible_rank.py).
exp_feasible_rank.py found that the evaluator's requests can be gamed: the pantry is the hidden recipe minus two
ingredients and the time limit is its own time, so a ranker on time, steps and ingredient count alone finds it (HR@10
0.80). Here a request is built without looking at the hidden recipe, which is just what the person cooked next:
  kitchen    the non-staple ingredients of the person's previous 3 recipes (2 of them expiring in 1-3 days)
  limits     random: budget $5-30, time limit 30/45/60/90/120 minutes or none, a random diet 30% of the time
  candidates the app's hard filter on that request, recipes posted on or before the day of the choice, minus the
             recipes the person named (their first 10); a request is kept when the next recipe passes the same filter
  person     as in the app: the liked and disliked recipes among their first 10 ratings
Every candidate meets exactly the conditions the hidden recipe meets, so the construction carries no information
(checked with a ranker on time, steps and ingredient count only). Pantry use, expiring food and cost are now honest.
  preference terms   the app's mix, popularity, P(choose); a ranker trained on feasible sets of TRAINING users (person
                     features only: the app's model scores are in-sample there); and a stack on VALIDATION users
  whole recommender  the app's score (default weights) and the same score with weights learned on validation requests;
                     a ranker on everything (preference signals + pantry use + expiring + cost) stacked on validation
Test: requests from the app's TEST users (up to 2 per user), every candidate ranked, HR@10 / HR@50 / mean percentile,
bootstrap over users. usage: python exp_kitchen_rank.py"""
import ctypes, json, os, sys, time, warnings
import numpy as np, pandas as pd
import lightgbm as lgb
warnings.filterwarnings('ignore')
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_llm_baseline as X
from taskx import TASKX_DIETS
from dev_env import load_env
import pref_data, choice_lab as cl
from pref_lab import make_split

WORK = os.path.join(HERE, '..', 'results', 'dev_work', 'kitchen_rank')
OUT = os.path.join(HERE, '..', 'results', 'exp_kitchen_rank.json')
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
N_NEG = 100
SHAPE = ['r_num7', 'd_num7', 'r_num8', 'd_num8', 'r_num9', 'd_num9']          # log minutes, steps, ingredients
SET_RANK = ['pop_log_count', 'pop_like_rate', 't_pop_past_log', 't_pop_30_log', 't_like_rate_past', 'sim_ing_like', 'sim_tag_like',
            'sim_ing_dis', 'sim_tag_dis', 'c_ing_like', 'c_tag_like', 'c_ing_last3', 'c_tag_last3', 'cf_like_rate', 'cf_n',
            'r_num0', 'r_num4', 'r_num7', 'r_num9', 't_recipe_age']
REC = ['pantry', 'expiring', 'cost', 'others']

ra, B = X.load_app()
choice, like = B['choice_model'], B['like_model']
W = dict(ra.DEFAULT_WEIGHTS)

# ---------------------------------------------------------------- requests
REQ = os.path.join(WORK, 'requests.json')
if os.path.exists(REQ):
    R = json.load(open(REQ))
else:
    ns = load_env()
    data, _ = pref_data.foodcom(ns, with_reviews=False)
    Rt = data['ratings']
    pool_plus = pd.concat([Rt.assign(rating=Rt['rating'].astype(float)), pref_data.hummus_interactions(ns, Rt)], ignore_index=True)
    S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
    assert len(B['recipe_name']) == S['n_items']
    sub = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
    posted = cl.to_day(sub.loc[B['recipe_ids'], 'submitted'].values)
    np.save(os.path.join(WORK, 'posted_day.npy'), posted)
    E = pd.concat([S['hist'], S['targ']]).sort_values(['u', 'rank'])
    E['day'] = cl.to_day(E['date'].values)
    log('share of target ratings on or after the recipe was posted: %.4f' % (E['day'].values >= posted[E['item'].values]).mean())
    I01, staple = B['ingredients_01'], B['is_staple']
    nonstaple = lambda r: [j for j in I01.indices[I01.indptr[r]:I01.indptr[r + 1]] if not staple[j]]
    groups = {'train': np.flatnonzero(~S['is_val'] & ~S['is_test']), 'val': np.flatnonzero(S['is_val']), 'test': np.flatnonzero(S['is_test'])}
    per_user = {'train': 2, 'val': 3, 'test': 2}
    rng = np.random.default_rng(0)
    R = {}
    for name, users in groups.items():
        reqs = []
        users_set = set(users.tolist())
        for u, g in E[E['u'].isin(users_set)].groupby('u'):
            items, ys, ranks, days = g['item'].values, g['y'].values, g['rank'].values, g['day'].values
            liked = [int(x) for x, yy, rr in zip(items, ys, ranks) if rr < 10 and yy == 1]
            disliked = [int(x) for x, yy, rr in zip(items, ys, ranks) if rr < 10 and yy != 1]
            if len(liked) < 2:
                continue
            pos = [i for i in range(len(items)) if ranks[i] >= 10 and ys[i] == 1 and i >= 3 and items[i] not in liked + disliked]
            for i in rng.permutation(pos)[:per_user[name] * 3]:          # extra tries: some next recipes will not fit
                kitchen = sorted({int(j) for r in items[i - 3:i] for j in nonstaple(int(r))})
                if len(kitchen) < 3:
                    continue
                soon = set(rng.choice(kitchen, min(2, len(kitchen)), replace=False).tolist())
                diet = [str(rng.choice(TASKX_DIETS))] if rng.random() < 0.3 else []
                tl = rng.choice([30, 45, 60, 90, 120, 0])
                reqs.append({'user': int(u), 'liked': liked, 'disliked': disliked, 'hidden': int(items[i]), 'day': int(days[i]),
                             'pantry': {str(B['col_name'][j]): (int(rng.integers(1, 4)) if j in soon else None) for j in kitchen},
                             'budget': float(rng.choice([5, 10, 15, 20, 30])), 'max_minutes': int(tl) if tl else None, 'diet': diet})
        R[name] = reqs
    json.dump(R, open(REQ, 'w'))
posted = np.load(os.path.join(WORK, 'posted_day.npy'))
log('candidate requests (before the fit check): %s' % {k: len(v) for k, v in R.items()})
rank_in = lambda v: pd.Series(v).rank(pct=True).values


def request_frame(q, gid, sample=None, seed=0):
    res = ra.rank_recipes(B, q['pantry'], lambda c: np.zeros(len(c)), budget=q['budget'], diet=q['diet'], max_minutes=q['max_minutes'])
    if not res['feasible']:
        return None
    cand, parts = np.asarray(res['recipes']), res['parts']
    named = set(q['liked'] + q['disliked'])
    keep = np.array([(r not in named) and (posted[r] <= q['day']) for r in cand])
    cand, parts = cand[keep], parts[keep].reset_index(drop=True)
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
    for c in REC:
        Xf[c] = parts[c].values
    Xf['q_cost'] = rank_in(Xf['cost'].values)
    Xf['app_score'] = W['preference'] * rank_in(Xf['app_mix'].values) + W['pantry'] * Xf['pantry'] + W['expiring'] * Xf['expiring'] \
        - W['cost'] * Xf['cost'] + W['others'] * Xf['others']
    Xf['y'] = (cand == q['hidden']).astype(int)
    Xf['req'], Xf['user'], Xf['n_cand'] = gid, q['user'], len(cand)
    if sample is not None and len(cand) > sample + 1:
        rng = np.random.default_rng(seed)
        others = np.flatnonzero(Xf['y'].values == 0)
        Xf = Xf.iloc[np.sort(np.r_[np.flatnonzero(Xf['y'].values == 1), rng.choice(others, sample, replace=False)])]
    return Xf.reset_index(drop=True)


def build(name, sample, limit):
    path = os.path.join(WORK, '%s.parquet' % name)
    if os.path.exists(path):
        return pd.read_parquet(path)
    frames, per, t = [], {}, time.time()
    for i, q in enumerate(R[name]):
        if per.get(q['user'], 0) >= limit:
            continue
        f = request_frame(q, i, sample, seed=i)
        if f is not None:
            frames.append(f); per[q['user']] = per.get(q['user'], 0) + 1
        if (i + 1) % 2000 == 0:
            log('  %s: %d tried, %d kept (%.0fs)' % (name, i + 1, len(frames), time.time() - t))
    D = pd.concat(frames, ignore_index=True)
    D.to_parquet(path)
    return D


TR = build('train', N_NEG, 2)
VA = build('val', N_NEG, 3)
log('training rows: train users %d (%d requests), val users %d (%d requests)' % (len(TR), TR['req'].nunique(), len(VA), VA['req'].nunique()))

person = list(dict.fromkeys(list(choice.feature_cols_) + list(like.feature_names_in_) + list(B['time_today'].columns)))
person += ['q_' + c for c in SET_RANK]
FEATS = {'shape check': SHAPE,
         'FR: person features': person,
         'FR+: person features + pantry, expiring, cost': person + REC + ['q_cost']}
STACK_P = ['q_lc', 'q_ll', 'q_taste', 'lc', 'll', 'app_mix', 'q_pop_log_count', 'q_t_pop_past_log']
LGB = dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, n_jobs=16, lambdarank_truncation_level=30)


def mean_above(D, s):
    d = pd.DataFrame({'req': D['req'].values, 's': s, 'y': D['y'].values})
    h = d[d['y'] == 1].set_index('req')['s']
    d['h'] = d['req'].map(h)
    return float((d['s'] > d['h']).groupby(d['req']).mean().mean())


def fit_rank(D, feats, seed=0):
    users = D['user'].unique()
    ho = set(np.random.default_rng(seed).choice(users, int(0.15 * len(users)), replace=False).tolist())
    m_ho = D['user'].isin(ho).values
    A, H = D[~m_ho].sort_values('req', kind='stable'), D[m_ho]
    m = lgb.LGBMRanker(n_estimators=800, random_state=seed, **LGB)
    m.fit(A[feats], A['y'], group=A.groupby('req', sort=False).size().values)
    sc = {n: mean_above(H, m.predict(H[feats], num_iteration=n)) for n in (25, 50, 100, 200, 300, 400, 600, 800)}
    n = min(sc, key=sc.get)
    D2 = D.sort_values('req', kind='stable')
    m_all = lgb.LGBMRanker(n_estimators=n, random_state=seed, **LGB).fit(D2[feats], D2['y'], group=D2.groupby('req', sort=False).size().values)
    log('  %-48s %d features, %d trees, held-out share ranked above the hidden %.3f' % (feats_name.get(id(feats), ''), len(feats), n, sc[n]))
    return m_all


feats_name = {}
models = {}
for k, f in FEATS.items():
    feats_name[id(f)] = k
    models[k] = fit_rank(TR, f)
for k in ('FR: person features', 'FR+: person features + pantry, expiring, cost'):
    VA['s_' + k[:3]] = models[k].predict(VA[FEATS[k]])
    VA['q_' + k[:3]] = VA.groupby('req')['s_' + k[:3]].rank(pct=True)
STACKS = {'stack: app signals': STACK_P,
          'stack: app signals + FR': STACK_P + ['s_FR:', 'q_FR:'],
          'stack: app signals + FR+ + pantry, expiring, cost': STACK_P + ['s_FR+', 'q_FR+'] + REC + ['q_cost']}
for k, f in STACKS.items():
    feats_name[id(f)] = k
    models[k] = fit_rank(VA, f)

# the app's score with its weights learned on validation requests (grid over the four non-preference weights)
grid = [(p, e, c, o) for p in (0, 0.5, 1, 2) for e in (0, 0.5, 1) for c in (0, 0.25, 0.5, 1) for o in (0, 0.5, 1)]
VA['pref_rank'] = VA.groupby('req')['app_mix'].rank(pct=True)
def hr10_val(w):
    s = VA['pref_rank'] + w[0] * VA['pantry'] + w[1] * VA['expiring'] - w[2] * VA['cost'] + w[3] * VA['others']
    return -mean_above(VA, s.values)
w_best = max(grid, key=hr10_val)
log('weights learned on validation requests (pantry, expiring, cost, others): %s; default %s' % (w_best, (W['pantry'], W['expiring'], W['cost'], W['others'])))


def evaluate(name, limit):
    rows, per, t = [], {}, time.time()
    for i, q in enumerate(R[name]):
        if per.get(q['user'], 0) >= limit:
            continue
        f = request_frame(q, i)
        if f is None:
            continue
        per[q['user']] = per.get(q['user'], 0) + 1
        for k in ('FR: person features', 'FR+: person features + pantry, expiring, cost'):
            f['s_' + k[:3]] = models[k].predict(f[FEATS[k]])
            f['q_' + k[:3]] = rank_in(f['s_' + k[:3]].values)
        pr = rank_in(f['app_mix'].values)
        terms = {'P: app mix': f['app_mix'].values, 'P: popularity': f['pop_log_count'].values, 'P: P(choose)': f['lc'].values,
                 'P: FR (feasible-set ranker)': f['s_FR:'].values, 'P: stack app signals': models['stack: app signals'].predict(f[STACK_P]),
                 'P: stack app signals + FR': models['stack: app signals + FR'].predict(f[STACKS['stack: app signals + FR']]),
                 'check: time, steps, ingredients only': models['shape check'].predict(f[SHAPE]),
                 'R: app score (default weights)': f['app_score'].values,
                 'R: app score, weights learned': pr + w_best[0] * f['pantry'] + w_best[1] * f['expiring'] - w_best[2] * f['cost'] + w_best[3] * f['others'],
                 'R: FR+ (ranker on everything)': f['s_FR+'].values,
                 'R: stack everything': models['stack: app signals + FR+ + pantry, expiring, cost'].predict(f[STACKS['stack: app signals + FR+ + pantry, expiring, cost']]),
                 'R: pantry use only': f['pantry'].values + 1e-6 * f['expiring'].values}
        h = int(np.flatnonzero(f['y'].values == 1)[0])
        row = {'req': i, 'user': q['user'], 'n': len(f)}
        for k, s in terms.items():
            s = np.asarray(s, float)
            row[k] = int((s > s[h]).sum() + ((s == s[h]) & (np.arange(len(s)) < h)).sum())
        rows.append(row)
        if len(rows) % 500 == 0:
            log('  %s: %d requests scored (%.0fs)' % (name, len(rows), time.time() - t))
    return pd.DataFrame(rows)


P = evaluate('test', 2)
P.to_csv(os.path.join(WORK, 'positions_test.csv'), index=False)
TERMS = [c for c in P.columns if c not in ('req', 'user', 'n')]
users = P['user'].unique()
by_user = P.groupby('user').indices
rng = np.random.default_rng(0)
boots = [np.concatenate([by_user[u] for u in rng.choice(users, len(users))]) for _ in range(2000)]
res = dict(n_test_requests=len(P), n_test_users=int(len(users)), median_candidates=float(P['n'].median()),
           train_requests=int(TR['req'].nunique()), val_requests=int(VA['req'].nunique()), weights_learned=w_best, terms={})
for k in TERMS:
    h10 = (P[k] < 10).values.astype(float)
    r = {'HR@10': float(h10.mean()), 'HR@50': float((P[k] < 50).mean()), 'mean percentile': float((100 * (P[k] + 0.5) / P['n']).mean())}
    for ref in ('P: app mix', 'P: popularity', 'R: app score (default weights)'):
        d = h10 - (P[ref] < 10).values
        bs = [d[b].mean() for b in boots]
        r['vs ' + ref] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    res['terms'][k] = r
    log('%-40s HR@10 %.3f HR@50 %.3f pct %5.1f | vs app mix %+.3f [%+.3f,%+.3f] | vs popularity %+.3f [%+.3f,%+.3f] | vs app score %+.3f [%+.3f,%+.3f]' % (
        k, r['HR@10'], r['HR@50'], r['mean percentile'], *r['vs P: app mix'], *r['vs P: popularity'], *r['vs R: app score (default weights)']))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('test: %d requests from %d users, median %d candidates' % (len(P), len(users), P['n'].median()))
log('done')
