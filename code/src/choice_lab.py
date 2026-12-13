# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A choice model: which recipe will a person choose to cook next?"""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from xgboost import XGBClassifier
try:
  from pref_lab import pair_features, XGB
except ImportError:
  pass

# features that use data from after the moment predicted
LATER_DATA = ['pop_like_rate', 'pop_log_count', 'cf_like_rate', 'cf_n', 'days_recipe_existed', 'pop_era_log_count']
# recipe recency features
RECENCY = ['t_recipe_age', 't_pop_180_log', 't_pop_30_log', 't_pop_7_log', 't_days_since_last', 't_author_pop_30_log',
           'r_frac_new_before', 'r_mean_log_age_before']


def to_day(d):
  return pd.to_datetime(d).values.astype('datetime64[D]').astype(np.int64)


def build_context(data, S, pool_ratings, authors=None, available_day=None):
  """Everything the choice features need for one dataset split S (from make_split)."""
  C = {'S': S, 'n_items': S['n_items']}
  ex_users = np.sort(S['hist']['user'].unique())
  uidx = pd.Series(np.arange(len(ex_users)), index=ex_users)
  R = data['ratings']
  E = R[R['user'].isin(ex_users)].sort_values(['user', 'date'], kind='stable').copy()
  E['rank'] = E.groupby('user').cumcount()
  E['u'] = uidx[E['user']].values
  E['y'] = (E['rating'] >= 4).astype(int)
  E['day'] = to_day(E['date'])
  E = E.reset_index(drop=True)
  C['E'] = E
  C['first_row'] = pd.Series(E.index.values, index=E['u'].values).groupby(level=0).min().reindex(range(S['n_u'])).values
  pool = pool_ratings[~pool_ratings['user'].isin(set(ex_users))]
  pday = to_day(pool['date']); C['d0'] = int(pday.min())
  item = pool['item'].values.astype(np.int64)
  C['k_all'] = np.sort(item * 100000 + (pday - C['d0']))
  stars = pool['rating'].notna().values
  C['k_rated'] = np.sort(item[stars] * 100000 + (pday[stars] - C['d0']))
  liked = (pool['rating'] >= 4).values
  C['k_liked'] = np.sort(item[liked] * 100000 + (pday[liked] - C['d0']))
  C['prior'] = S['prior']
  avail = S['item_first_day'].copy() if available_day is None else np.asarray(available_day).copy()
  C['avail'] = avail
  C['avail_order'] = np.argsort(avail, kind='stable'); C['avail_sorted'] = avail[C['avail_order']]
  C['pop_weight'] = S['pop_count'] + 1.0
  C['auth'] = None if authors is None else pd.factorize(np.asarray(authors))[0]
  C['n_auth'] = 0 if authors is None else int(C['auth'].max()) + 1
  if authors is not None:
    C['k_auth'] = np.sort(C['auth'][item].astype(np.int64) * 100000 + (pday - C['d0']))
    C['k_auth_posts'] = np.sort(C['auth'].astype(np.int64) * 100000 + (avail - C['d0']))
  C['rated'] = set(zip(E['u'], E['item']))
  C['end_day'] = int(max(E['day'].max(), pday.max()))
  g = E.groupby('u')
  n = E['rank'].replace(0, np.nan)
  dis = (E['rating'] <= 3).astype(float)
  prev = g['rating'].shift(1)
  C['ustats'] = pd.DataFrame({
      'r_n_before': E['rank'].astype(float),
      'r_mean_before': (g['rating'].cumsum() - E['rating']) / n,
      'r_frac_disliked_before': (dis.groupby(E['u']).cumsum() - dis) / n,
      'r_last3_mean': prev.groupby(E['u']).transform(lambda s: s.rolling(3, min_periods=1).mean()),
      'r_days_since_prev': (E['day'] - g['day'].shift(1)).astype(float)})
  age_at = (E['day'].values - avail[E['item'].values]).astype(float)
  pop_at = np.log1p(_count(C, C['k_all'], E['item'].values, START, E['day'].values))
  for name, v in [('r_frac_new_before', (age_at < 30).astype(float)), ('r_mean_log_age_before', np.log1p(np.maximum(age_at, 0))),
                  ('r_mean_pop_before', pop_at)]:
    v = pd.Series(v)
    C['ustats'][name] = (v.groupby(E['u'].values).cumsum() - v) / n
  C['ustats'] = C['ustats'].astype(np.float32)
  return C


START = None


def _count(C, keys, ids, lo, hi):
  """events of each id (recipe or author) with day in [lo, hi); keys = id * 100000 + (day - d0)"""
  base = np.asarray(ids).astype(np.int64) * 100000 - C['d0']
  lo = C['d0'] - 50000 if lo is START else lo
  return np.searchsorted(keys, base + hi) - np.searchsorted(keys, base + lo)


def time_feats(C, r, tday):
  """recipe age and popularity / like rate from other users' activity BEFORE the day"""
  r, tday = np.asarray(r), np.asarray(tday)
  n_past = _count(C, C['k_all'], r, START, tday)
  rated = _count(C, C['k_rated'], r, START, tday)
  liked = _count(C, C['k_liked'], r, START, tday)
  base = r.astype(np.int64) * 100000 - C['d0']
  i = np.searchsorted(C['k_all'], base + tday) - 1
  last = np.where(n_past > 0, C['k_all'][np.maximum(i, 0)] - base, -10**6)
  out = pd.DataFrame({'t_recipe_age': (tday - C['avail'][r]).astype(float), 't_pop_past_log': np.log1p(n_past),
                       't_pop_180_log': np.log1p(_count(C, C['k_all'], r, tday - 180, tday)),
                       't_pop_30_log': np.log1p(_count(C, C['k_all'], r, tday - 30, tday)),
                       't_pop_7_log': np.log1p(_count(C, C['k_all'], r, tday - 7, tday)),
                       't_days_since_last': np.minimum(tday - last, 10000).astype(float),
                       't_like_rate_past': (liked + 10 * C['prior']) / (rated + 10)})
  if C['auth'] is not None:
    a = C['auth'][r]
    out['t_author_pop_past_log'] = np.log1p(_count(C, C['k_auth'], a, START, tday))
    out['t_author_pop_30_log'] = np.log1p(_count(C, C['k_auth'], a, tday - 30, tday))
    out['t_author_posts_past_log'] = np.log1p(_count(C, C['k_auth_posts'], a, START, tday + 1))
  return out


def taste_feats(C, n_pairs, pidx, cand, prior_rows, prior_items, prior_y, last_rows, last_items):
  """Similarity of each candidate to the person's earlier recipes, and their history with its author."""
  S, cand = C['S'], np.asarray(cand)
  out = {}
  mats = [('ing', S['ingr_t'])] + ([('tag', S['tags_t'])] if 'tags_t' in S else [])
  for name, M in mats:
    for tag, rr, cc, w in [('like', prior_rows, prior_items, (np.asarray(prior_y) == 1).astype(float)),
                           ('dis', prior_rows, prior_items, (np.asarray(prior_y) == 0).astype(float)),
                           ('last3', last_rows, last_items, np.ones(len(last_rows)))]:
      P = sparse.csr_matrix((w, (rr, cc)), shape=(n_pairs, C['n_items']))
      prof = normalize(P @ M).tocsr()
      vals = np.zeros(len(cand))
      for c0 in range(0, len(cand), 100000):
        sl = slice(c0, c0 + 100000)
        vals[sl] = np.asarray(prof[pidx[sl]].multiply(M[cand[sl]]).sum(axis=1)).ravel()
      out['c_%s_%s' % (name, tag)] = vals
  if C['auth'] is not None:
    a_prior = C['auth'][np.asarray(prior_items, dtype=int)]
    PA = sparse.csr_matrix((np.ones(len(prior_rows)), (prior_rows, a_prior)), shape=(n_pairs, C['n_auth']))
    PAL = sparse.csr_matrix(((np.asarray(prior_y) == 1).astype(float), (prior_rows, a_prior)), shape=(n_pairs, C['n_auth']))
    a = C['auth'][cand]
    out['c_author_n'] = np.asarray(PA[pidx, a]).ravel()
    out['c_author_liked'] = np.asarray(PAL[pidx, a]).ravel()
  return pd.DataFrame(out)


def rolling_taste(C, u, rank, cand):
  """taste_feats where each row's earlier recipes = all of that user's ratings before `rank`"""
  u, rank = np.asarray(u), np.asarray(rank)
  pkey, pidx = np.unique(u.astype(np.int64) * 1000 + rank, return_inverse=True)
  pu, pk = (pkey // 1000).astype(int), (pkey % 1000).astype(int)
  def pairs(t, start):
    rows = np.repeat(np.arange(len(pu)), t)
    offs = np.arange(t.sum()) - np.repeat(np.cumsum(t) - t, t)
    return rows, np.repeat(start, t) + offs
  r_all, c_all = pairs(pk, C['first_row'][pu])
  t3 = np.minimum(pk, 3)
  r3, c3 = pairs(t3, C['first_row'][pu] + pk - t3)
  E = C['E']
  return taste_feats(C, len(pkey), pidx, cand, r_all, E['item'].values[c_all], E['y'].values[c_all], r3, E['item'].values[c3])


def _features_block(C, u, rank, tday, cand):
  ust = C['ustats'].values[C['first_row'][u] + rank]
  return pd.concat([pair_features(C['S'], u, cand, use_reviews=False).reset_index(drop=True),
                    time_feats(C, cand, tday).astype(np.float32),
                    rolling_taste(C, u, rank, cand).astype(np.float32),
                    pd.DataFrame(ust, columns=C['ustats'].columns)], axis=1)


def choice_features(C, u, rank, tday, cand, chunk=400000):
  """features for rows (user u at their rank-th rating, on day tday, candidate recipe cand), in user-sorted chunks"""
  u, rank, tday, cand = map(np.asarray, (u, rank, tday, cand))
  order = np.lexsort((rank, u))
  parts = [_features_block(C, u[o], rank[o], tday[o], cand[o]) for o in np.array_split(order, max(1, int(np.ceil(len(u) / chunk))))]
  X = pd.concat(parts, ignore_index=True)
  X.index = order
  return X.sort_index()


def sample_negatives_at(C, u, tday, n, rng, how='uniform'):
  """n recipes per row that existed on that day and that the user never rated."""
  u = np.repeat(np.asarray(u), n); tday = np.repeat(np.asarray(tday), n)
  k = np.maximum(np.searchsorted(C['avail_sorted'], tday, side='right'), 1)
  if how == 'uniform':
    r = C['avail_order'][(rng.random(len(k)) * k).astype(int)]
  else:
    r = np.empty(len(k), dtype=int); todo = np.arange(len(k)); p = C['pop_weight'] / C['pop_weight'].sum()
    for _ in range(20):
      if len(todo) == 0:
        break
      draw = rng.choice(C['n_items'], size=len(todo), p=p)
      ok = C['avail'][draw] <= tday[todo]
      r[todo[ok]] = draw[ok]; todo = todo[~ok]
    if len(todo):
      r[todo] = C['avail_order'][(rng.random(len(todo)) * k[todo]).astype(int)]
  keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(u.tolist(), r.tolist())), bool, len(u))
  return u[keep], r[keep], tday[keep], keep


def targets(C, lo=10, hi=60):
  """the recipes each user chose at ranks lo..hi-1 (the same target ratings as Milestone 2)"""
  E = C['E']
  return E[(E['rank'] >= lo) & (E['rank'] < hi)].reset_index(drop=True)


def training_rows(C, n_uniform=3, n_popular=3, n_any=2, seed=0):
  """Training users' chosen recipes (label 1) and recipes they did not choose (label 0)."""
  S = C['S']; T = targets(C)
  trP = T[~S['is_test'][T['u'].values]]
  rng = np.random.default_rng(seed)
  U, Rr, K, D, kind = [trP['u'].values], [trP['item'].values], [trP['rank'].values], [trP['day'].values], [np.full(len(trP), 'chosen')]
  G = [np.arange(len(trP))]
  for how, n in [('uniform', n_uniform), ('popular', n_popular)]:
    if n:
      nu, nr, nd, keep = sample_negatives_at(C, trP['u'].values, trP['day'].values, n, rng, how)
      U.append(nu); Rr.append(nr); D.append(nd); K.append(np.repeat(trP['rank'].values, n)[keep]); kind.append(np.full(len(nu), how))
      G.append(np.repeat(np.arange(len(trP)), n)[keep])
  if n_any:
    nu, nr, nd = np.repeat(trP['u'].values, n_any), rng.integers(0, C['n_items'], len(trP) * n_any), np.repeat(trP['day'].values, n_any)
    keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(nu.tolist(), nr.tolist())), bool, len(nu))
    U.append(nu[keep]); Rr.append(nr[keep]); D.append(nd[keep]); K.append(np.repeat(trP['rank'].values, n_any)[keep])
    kind.append(np.full(keep.sum(), 'any')); G.append(np.repeat(np.arange(len(trP)), n_any)[keep])
  u, r, k, d, kind, grp = map(np.concatenate, (U, Rr, K, D, kind, G))
  return {'X': choice_features(C, u, k, d, r), 'y': (kind == 'chosen').astype(int), 'kind': kind, 'val': S['is_val'][u],
          'grp': grp}


_device = []
def xgb_device():
  """'cuda' when XGBoost really trains on a GPU here, else 'cpu'."""
  if not _device:
    import json, warnings
    try:
      with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = XGBClassifier(n_estimators=1, device='cuda', tree_method='hist').fit(np.zeros((4, 1)), [0, 1, 0, 1])
      used = json.loads(m.get_booster().save_config())['learner']['generic_param'].get('device', 'cpu')
      _device.append('cuda' if used.startswith('cuda') else 'cpu')
    except Exception:
      _device.append('cpu')
  return _device[0]


def fit_choice(TR, cols, negatives=('uniform',), params=None, seed=0):
  """XGBoost on the chosen rows and the selected kinds of negatives; early stopping on validation users"""
  keep = (TR['kind'] == 'chosen') | np.isin(TR['kind'], negatives)
  X, y, val = TR['X'].loc[keep, cols], TR['y'][keep], TR['val'][keep]
  p = dict(XGB, random_state=67 + seed, device=xgb_device()); p.update(params or {})
  m = XGBClassifier(objective='binary:logistic', **p)
  m.fit(X[~val], y[~val], eval_set=[(X[val], y[val])], verbose=False)
  m.set_params(device='cpu')
  m.feature_cols_ = list(cols)
  return m


def eval_sets(C, users_mask, n_pos=8000, seed=1, protocols=('available', 'available-popular', 'all-recipes')):
  """Positives and 99 negatives each, per protocol."""
  T = targets(C)
  pos = T[users_mask[T['u'].values]]
  pos = pos.sample(min(n_pos, len(pos)), random_state=seed).reset_index(drop=True)
  rng = np.random.default_rng(seed)
  out = {'pos': pos, 'Xp': choice_features(C, pos['u'].values, pos['rank'].values, pos['day'].values, pos['item'].values),
         'protocols': {}}
  for proto in protocols:
    if proto == 'all-recipes':
      u = np.repeat(pos['u'].values, 99); r = rng.integers(0, C['n_items'], len(u)); d = np.repeat(pos['day'].values, 99)
      keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(u.tolist(), r.tolist())), bool, len(u))
      u, r, d = u[keep], r[keep], d[keep]
    else:
      u, r, d, keep = sample_negatives_at(C, pos['u'].values, pos['day'].values, 99, rng,
                                          'uniform' if proto == 'available' else 'popular')
    grp = np.repeat(np.arange(len(pos)), 99)[keep]
    k = np.repeat(pos['rank'].values, 99)[keep]
    out['protocols'][proto] = {'grp': grp, 'Xn': choice_features(C, u, k, d, r)}
  return out


def ranks_of(score_pos, grp, score_neg):
  """per positive: how many of its own negatives score at least as high (0 = first place; ties count against it)"""
  order = np.lexsort((score_neg, grp))
  g_sorted, s_sorted = grp[order], score_neg[order]
  start = np.searchsorted(g_sorted, np.arange(len(score_pos)), side='left')
  end = np.searchsorted(g_sorted, np.arange(len(score_pos)), side='right')
  return np.array([e - (b + np.searchsorted(s_sorted[b:e], s, side='left')) for b, e, s in zip(start, end, score_pos)])


def hits(score_pos, grp, score_neg, K=10):
  """per positive: hit@K and NDCG@K of its rank among its own negatives"""
  ranks = ranks_of(score_pos, grp, score_neg)
  hit = ranks < K
  return hit.astype(float), np.where(hit, 1 / np.log2(ranks + 2), 0.0)


def evaluate(ev, scorers, n_boot=300, seed=0, segments=True):
  """HR@10 and NDCG@10 per protocol, with bootstrap intervals and segments."""
  pos = ev['pos']
  uniq, inv = np.unique(pos['u'].values, return_inverse=True)
  cnt = np.bincount(inv)
  rng = np.random.default_rng(seed)
  boots = [rng.integers(0, len(uniq), len(uniq)) for _ in range(n_boot)]
  new = ev['Xp']['t_pop_past_log'].values < np.log1p(5)
  short = pos['rank'].values < 20
  late = pos['day'].values >= np.median(pos['day'].values)
  rows = []
  for name, f in scorers.items():
    sp = f(ev['Xp'])
    for proto, P in ev['protocols'].items():
      h, nd = hits(sp, P['grp'], f(P['Xn']))
      row = {'model': name, 'test': proto, 'HR@10': h.mean(), 'NDCG@10': nd.mean()}
      if proto == 'available':
        per_user = np.bincount(inv, weights=h)
        bs = [per_user[b].sum() / cnt[b].sum() for b in boots]
        row['HR@10 low'], row['HR@10 high'] = np.percentile(bs, [2.5, 97.5])
        if segments:
          row['new recipes (<5 earlier ratings)'] = h[new].mean()
          row['established recipes'] = h[~new].mean()
          row['short history (ranks 11-20)'] = h[short].mean()
          row['long history (ranks 21-60)'] = h[~short].mean()
          row['earlier half of dates'] = h[~late].mean()
          row['later half of dates'] = h[late].mean()
      rows.append(row)
  return pd.DataFrame(rows)


def model_scorer(m):
  return lambda X: m.predict_proba(X[m.feature_cols_])[:, 1]
