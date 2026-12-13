# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Preference experiments shared by both datasets (Food.com, Allrecipes)."""
import time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


def tfidf(M):
  df = np.asarray((M > 0).sum(axis=0)).ravel()
  idf = np.log((1 + M.shape[0]) / (1 + df))
  return normalize(M @ sparse.diags(idf)).tocsr()


def row_dot(A, B, u, r):
  return np.asarray(A[u].multiply(B[r]).sum(axis=1)).ravel()


# split
def make_split(data, k, min_ratings, t0, t1, seed=42, review_vec=None, max_users=None, like_threshold=4,
               pool_ratings=None, extra_train=None):
  """History = each example user's first k ratings; targets = ratings with rank in [t0, t1)."""
  R = data['ratings'].sort_values(['user', 'date'], kind='stable').copy()
  R['rank'] = R.groupby('user').cumcount()
  cnt = R.groupby('user').size()
  ex_users = np.sort(cnt[cnt >= min_ratings].index.values)
  if max_users is not None and len(ex_users) > max_users:
    ex_users = np.sort(np.random.default_rng(seed + 1).choice(ex_users, max_users, replace=False))
  uidx = pd.Series(np.arange(len(ex_users)), index=ex_users)
  rng = np.random.default_rng(seed)
  perm = rng.permutation(len(ex_users))
  is_test = np.zeros(len(ex_users), bool); is_test[perm[:int(0.2 * len(ex_users))]] = True
  rest = perm[int(0.2 * len(ex_users)):]
  is_val = np.zeros(len(ex_users), bool); is_val[rest[:int(0.2 * len(rest))]] = True
  E = R[R['user'].isin(ex_users)].copy()
  E['u'] = uidx[E['user']].values
  E['y'] = (E['rating'] >= like_threshold).astype(int)
  hist = E[E['rank'] < k]
  targ = E[(E['rank'] >= t0) & (E['rank'] < t1)]
  skip_users = set(ex_users)
  if extra_train is not None:
    X = extra_train[~extra_train['user'].isin(skip_users)].sort_values(['user', 'date'], kind='stable').copy()
    X['rank'] = X.groupby('user').cumcount()
    n_x = X.groupby('user')['rank'].transform('size')
    X['k_u'] = np.minimum(k, n_x // 2)
    X = X[X['k_u'] >= 2]
    xu = np.sort(X['user'].unique())
    X['u'] = len(ex_users) + pd.Series(np.arange(len(xu)), index=xu)[X['user']].values
    X['y'] = (X['rating'] >= like_threshold).astype(int)
    hist = pd.concat([hist, X[X['rank'] < X['k_u']]])
    targ = pd.concat([targ, X[(X['rank'] >= X['k_u']) & (X['rank'] < X['k_u'] + 50)]])
    E = pd.concat([E, X])
    is_test = np.r_[is_test, np.zeros(len(xu), bool)]
    is_val = np.r_[is_val, np.zeros(len(xu), bool)]
    skip_users |= set(xu)
  P = R if pool_ratings is None else pool_ratings
  pool = P[~P['user'].isin(skip_users)]
  n_items, n_u = data['ingr'].shape[0], len(is_test)
  S = dict(k=k, n_u=n_u, n_items=n_items, is_test=is_test, is_val=is_val, hist=hist, targ=targ,
           rated=set(zip(E['u'], E['item'])))
  has_stars = pool['rating'].notna().values
  S['pop_count'] = np.bincount(pool['item'], minlength=n_items).astype(float)
  S['pop_rated'] = np.bincount(pool['item'], weights=has_stars, minlength=n_items)
  S['pop_liked'] = np.bincount(pool['item'], weights=(pool['rating'] >= like_threshold), minlength=n_items)
  S['prior'] = (pool['rating'][has_stars] >= like_threshold).mean()
  day = lambda d: pd.to_datetime(d).values.astype('datetime64[D]').astype(np.int64)
  pday = day(pool['date'])
  first = np.full(n_items, pday.max(), dtype=np.int64)
  np.minimum.at(first, pool['item'].values, pday)
  S['item_first_day'] = first
  S['user_end_day'] = pd.Series(day(hist['date']), index=hist['u'].values).groupby(level=0).max().reindex(range(n_u)).values
  key = pool['item'].values.astype(np.int64) * 100000 + (pday - pday.min())
  S['pool_key'], S['pool_day0'] = np.sort(key), pday.min()
  def U(h):
    return sparse.csr_matrix((np.ones(len(h)), (h['u'], h['item'])), shape=(n_u, n_items))
  S['H_like'], S['H_dis'] = U(hist[hist['y'] == 1]), U(hist[hist['y'] == 0])
  S['ingr_t'] = tfidf(data['ingr'])
  S['p_ing_like'] = normalize(S['H_like'] @ S['ingr_t']).tocsr()
  S['p_ing_dis'] = normalize(S['H_dis'] @ S['ingr_t']).tocsr()
  if data.get('tags') is not None:
    S['tags_t'] = tfidf(data['tags'])
    S['p_tag_like'] = normalize(S['H_like'] @ S['tags_t']).tocsr()
    S['p_tag_dis'] = normalize(S['H_dis'] @ S['tags_t']).tocsr()
  num = data['num']
  S['num'] = num
  S['u_avg_num'] = pd.DataFrame(num[hist['item']]).groupby(hist['u'].values).mean().reindex(range(n_u)).values
  g = hist.groupby('u')
  S['u_mean'] = g['rating'].mean().reindex(range(n_u)).values
  S['u_ndis'] = g['y'].apply(lambda s: (s == 0).sum()).reindex(range(n_u)).values
  pj = pd.Series(np.arange(pool['user'].nunique()), index=np.unique(pool['user']))[pool['user']].values
  L = sparse.csr_matrix(((pool['rating'] >= like_threshold).astype(float), (pj, pool['item'])), shape=(pj.max() + 1, n_items))
  A = sparse.csr_matrix((has_stars.astype(float), (pj, pool['item'])), shape=(pj.max() + 1, n_items))
  S['M_like'] = (S['H_like'] @ L.T).tocsr()
  S['Lc'], S['Ac'] = L.tocsc(), A.tocsc()
  if review_vec is not None:
    rv = review_vec['vec']
    hl, hd = hist[hist['y'] == 1], hist[hist['y'] == 0]
    def P(h):
      M = sparse.csr_matrix((np.ones(len(h)), (h['u'].values, np.arange(len(h)))), shape=(n_u, len(h)))
      return normalize(np.asarray(M @ rv[h.index.values]))
    S['p_rev_like'], S['p_rev_dis'] = P(hl), P(hd)
    S['item_text'] = review_vec['item_text']
    has_text = pool.index.values < rv.shape[0]
    pr = pool.index.values[has_text]
    Mi = sparse.csr_matrix((np.ones(len(pr)), (pool['item'].values[has_text], np.arange(len(pr)))), shape=(n_items, len(pr)))
    S['item_rev'] = normalize(np.asarray(Mi @ rv[pr]))
  return S


# features
def pair_features(S, u, r, use_reviews=True, chunk=50000):
  u, r = np.asarray(u), np.asarray(r)
  if len(u) > chunk:
    return pd.concat([pair_features(S, u[i:i + chunk], r[i:i + chunk], use_reviews, chunk)
                      for i in range(0, len(u), chunk)], ignore_index=True)
  X = {}
  c, s = S['pop_count'][r], S['pop_liked'][r]
  X['pop_like_rate'] = (s + 10 * S['prior']) / (S.get('pop_rated', S['pop_count'])[r] + 10)
  X['pop_log_count'] = np.log1p(c)
  end = S['user_end_day'][u]
  X['days_recipe_existed'] = end - S['item_first_day'][r]
  base = r.astype(np.int64) * 100000 - S['pool_day0']
  X['pop_era_log_count'] = np.log1p(np.searchsorted(S['pool_key'], base + end + 365) - np.searchsorted(S['pool_key'], base + end - 365))
  num, avg = S['num'], S['u_avg_num']
  for j in range(num.shape[1]):
    X['r_num%d' % j] = num[r, j]
    X['d_num%d' % j] = np.abs(num[r, j] - avg[u, j])
  X['u_mean_rating'], X['u_n_disliked'] = S['u_mean'][u], S['u_ndis'][u]
  X['sim_ing_like'] = row_dot(S['p_ing_like'], S['ingr_t'], u, r)
  X['sim_ing_dis'] = row_dot(S['p_ing_dis'], S['ingr_t'], u, r)
  if 'p_tag_like' in S:
    X['sim_tag_like'] = row_dot(S['p_tag_like'], S['tags_t'], u, r)
    X['sim_tag_dis'] = row_dot(S['p_tag_dis'], S['tags_t'], u, r)
  Mu = S['M_like'][u]
  liked = np.asarray(Mu.multiply(S['Lc'][:, r].T).sum(axis=1)).ravel()
  rated = np.asarray(Mu.multiply(S['Ac'][:, r].T).sum(axis=1)).ravel()
  X['cf_like_rate'] = (liked + 10 * S['prior']) / (rated + 10)
  X['cf_n'] = np.log1p(rated)
  if use_reviews and 'p_rev_like' in S:
    dense_dot = lambda A, B: np.einsum('ij,ij->i', A[u], B[r])
    X['rev_like_vs_recipe'] = dense_dot(S['p_rev_like'], S['item_text'])
    X['rev_dis_vs_recipe'] = dense_dot(S['p_rev_dis'], S['item_text'])
    X['rev_like_vs_others'] = dense_dot(S['p_rev_like'], S['item_rev'])
    X['rev_dis_vs_others'] = dense_dot(S['p_rev_dis'], S['item_rev'])
  return pd.DataFrame(X).astype(np.float32)


# models
XGB = dict(n_estimators=1000, learning_rate=0.1, max_depth=6, reg_lambda=10.0, tree_method='hist',
           random_state=67, early_stopping_rounds=50, eval_metric='logloss')


def fit_xgb(X, y, is_val):
  m = XGBClassifier(objective='binary:logistic', **XGB)
  m.fit(X[~is_val], y[~is_val], eval_set=[(X[is_val], y[is_val])], verbose=False)
  return m


def sample_negatives(S, users, n, rng, how):
  """n unrated items per user: 'uniform' over all recipes, or 'popular' in proportion to pool counts."""
  p = None
  if how == 'popular':
    p = S['pop_count'] / S['pop_count'].sum()
  out_u, out_r = [], []
  for u in users:
    cand = rng.choice(S['n_items'], size=int(n * 1.3) + 5, p=p)
    cand = [x for x in dict.fromkeys(cand) if (u, x) not in S['rated']][:n]
    out_u += [u] * len(cand); out_r += cand
  return np.array(out_u), np.array(out_r)


def user_auc(u, y, p):
  # mean per-user ROC AUC (rank-based)
  d = pd.DataFrame({'u': u, 'y': np.asarray(y, dtype=float), 'p': p})
  d['rk'] = d.groupby('u')['p'].rank(method='average')
  d['rk_pos'] = d['rk'] * d['y']
  g = d.groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rpos=('rk_pos', 'sum'))
  g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
  nneg = g['n'] - g['npos']
  return float(((g['rpos'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * nneg)).mean())


def hit_ndcg(pos_u, pos_s, neg_u, neg_s, K=10):
  """Rank each positive against its user's negatives (ties count against the positive)."""
  neg = pd.DataFrame({'u': neg_u, 's': neg_s}).groupby('u')['s'].apply(np.sort).to_dict()
  ranks = np.array([len(neg[u]) - np.searchsorted(neg[u], s, side='left') for u, s in zip(pos_u, pos_s)])
  hit = ranks < K
  return float(hit.mean()), float(np.where(hit, 1 / np.log2(ranks + 2), 0).mean())


def run_experiment(data, k, min_ratings, t0, t1, seed=42, review_vec=None, n_eval_neg=99, label='', verbose=True,
        diagnostics=False, use_reviews=True, S=None, drop_cols=(), max_users=None, like_threshold=4, extra_fn=None,
        pool_ratings=None, extra_train=None):
  t = time.time()
  made_here = S is None
  if made_here:
    S = make_split(data, k, min_ratings, t0, t1, seed, review_vec, max_users, like_threshold, pool_ratings, extra_train)
  rng = np.random.default_rng(seed)
  T = S['targ']
  te = S['is_test'][T['u'].values]
  va = S['is_val'][T['u'].values]
  out = {'label': label, 'k': k, 'users': int(S['n_u']), 'test_users': int(S['is_test'].sum()),
         'train_targets': int((~te).sum()), 'test_targets': int(te.sum())}
  # like model
  feats = lambda uu, rr: pair_features(S, uu, rr, use_reviews).drop(columns=list(drop_cols)).assign(**(extra_fn(S, uu, rr) if extra_fn else {}))
  Xl = feats(T['u'].values, T['item'].values)
  yl = T['y'].values
  ml = fit_xgb(Xl[~te], yl[~te], va[~te])
  pl = ml.predict_proba(Xl[te])[:, 1]
  out['like_pooled_auc'] = float(roc_auc_score(yl[te], pl))
  out['like_per_user_auc'] = user_auc(T['u'].values[te], yl[te], pl)
  out['like_per_user_auc_popularity'] = user_auc(T['u'].values[te], yl[te], Xl['pop_like_rate'].values[te])
  # cook model
  tr_rows = T[~te]
  nu, nr = sample_negatives(S, np.repeat(tr_rows['u'].values, 3), 1, rng, 'uniform')
  cu = np.r_[tr_rows['u'].values, nu]; cr = np.r_[tr_rows['item'].values, nr]
  cy = np.r_[np.ones(len(tr_rows)), np.zeros(len(nu))]
  Xc = feats(cu, cr)
  mc = fit_xgb(Xc, cy, S['is_val'][cu])
  # evaluation on test users
  test_users = np.flatnonzero(S['is_test'])
  pos = T[te]
  Xpos = Xl[te]
  pc_pos = mc.predict_proba(Xpos)[:, 1]
  for how in ['uniform', 'popular']:
    if 'eval_neg' in S and how in S['eval_neg']:
      eu, er = S['eval_neg'][how]
    else:
      eu, er = sample_negatives(S, test_users, n_eval_neg, rng, how)
      S.setdefault('eval_neg', {})[how] = (eu, er)
    Xn = feats(eu, er)
    pc_neg = mc.predict_proba(Xn)[:, 1]
    pl_neg = ml.predict_proba(Xn)[:, 1]
    out['cook_hr10_' + how], out['cook_ndcg10_' + how] = hit_ndcg(pos['u'].values, pc_pos, eu, pc_neg)
    out['pop_hr10_' + how], _ = hit_ndcg(pos['u'].values, Xpos['pop_log_count'].values + 1e-6 * Xpos['pop_like_rate'].values,
                                         eu, Xn['pop_log_count'].values + 1e-6 * Xn['pop_like_rate'].values)
    out['like_model_hr10_' + how], _ = hit_ndcg(pos['u'].values, pl, eu, pl_neg)
    if how == 'uniform':
      liked = pos['y'].values == 1
      dis_u, dis_r = pos['u'].values[~liked], pos['item'].values[~liked]
      pop_pos = Xpos['pop_log_count'].values + 1e-6 * Xpos['pop_like_rate'].values
      pop_neg = Xn['pop_log_count'].values + 1e-6 * Xn['pop_like_rate'].values
      for name, sp, sn, sd in [('popularity', pop_pos, pop_neg, pop_pos[~liked]),
                               ('cook', pc_pos, pc_neg, pc_pos[~liked]),
                               ('like', pl, pl_neg, pl[~liked]),
                               ('cook_x_like', pc_pos * pl, pc_neg * pl_neg, (pc_pos * pl)[~liked])]:
        out['liked_hr10_' + name], out['liked_ndcg10_' + name] = hit_ndcg(
          pos['u'].values[liked], sp[liked], np.r_[eu, dis_u], np.r_[sn, sd])
      out['cook_per_user_auc_uniform'] = user_auc(np.r_[pos['u'].values, eu], np.r_[np.ones(len(pos)), np.zeros(len(eu))],
                                                      np.r_[pc_pos, pc_neg])
    if diagnostics and how == 'popular':
      allX = pd.concat([Xpos.reset_index(drop=True), Xn.reset_index(drop=True)])
      au = np.r_[pos['u'].values, eu]; ay = np.r_[np.ones(len(pos)), np.zeros(len(eu))]
      diag = {}
      for col in allX.columns:
        a = user_auc(au, ay, allX[col].values)
        diag[col] = max(a, 1 - a)
      out['diag_cook_popular'] = diag
  if diagnostics:
    diag = {}
    for col in Xl.columns:
      a = user_auc(T['u'].values[te], yl[te], Xl[col].values[te])
      diag[col] = max(a, 1 - a)
    out['diag_like'] = diag
  gain = pd.Series(mc.get_booster().get_score(importance_type='total_gain'))
  out['cook_top_gain'] = (gain / gain.sum()).sort_values(ascending=False).head(6).round(3).to_dict()
  gain = pd.Series(ml.get_booster().get_score(importance_type='total_gain'))
  out['like_top_gain'] = (gain / gain.sum()).sort_values(ascending=False).head(6).round(3).to_dict()
  out['seconds'] = round(time.time() - t)
  if verbose:
    print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in out.items() if not k_.startswith('diag')}, flush=True)
  if made_here:
    S['models'] = (ml, mc)
  S.setdefault('models_by_label', {})[label] = (ml, mc)
  return out, S


# matrix factorization baselines
def run_bpr(data, S, hybrid=False, dim=64, epochs=8, lr=0.01, reg=1e-5, batch=4096, seed=0, verbose=True,
            train_targets=True, return_scorer=False):
  """BPR matrix factorization (Rendle et al. 2009), optionally with ingredient embeddings."""
  import torch
  torch.manual_seed(seed)
  t = time.time()
  R = data['ratings']
  T, H = S['targ'], S['hist']
  te_rows = S['is_test'][T['u'].values]
  ex_users = set(H['user'])
  pool = R[~R['user'].isin(ex_users)]
  pid = pd.Series(np.arange(pool['user'].nunique()), index=np.unique(pool['user']))
  keep = ~te_rows if train_targets else np.zeros(len(T), bool)
  users = np.r_[S['n_u'] + pid[pool['user']].values, H['u'].values, T['u'].values[keep]]
  items = np.r_[pool['item'].values, H['item'].values, T['item'].values[keep]]
  n_users = S['n_u'] + len(pid)
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  U = torch.nn.Embedding(n_users, dim).to(dev); V = torch.nn.Embedding(S['n_items'], dim).to(dev)
  b = torch.nn.Embedding(S['n_items'], 1).to(dev)
  for e in (U, V): torch.nn.init.normal_(e.weight, std=0.05)
  torch.nn.init.zeros_(b.weight)
  params = list(U.parameters()) + list(V.parameters()) + list(b.parameters())
  if hybrid:
    ing = data['ingr'].tocsr()
    W = torch.nn.EmbeddingBag(ing.shape[1], dim, mode='mean').to(dev)
    torch.nn.init.normal_(W.weight, std=0.05)
    params += list(W.parameters())
    ing_idx = torch.tensor(ing.indices, dtype=torch.long, device=dev)
    ing_ptr = torch.tensor(ing.indptr, dtype=torch.long, device=dev)
  def item_vec(i):
    v = V(i)
    if hybrid:
      starts, ends = ing_ptr[i], ing_ptr[i + 1]
      lens = ends - starts
      flat = torch.repeat_interleave(starts, lens) + (torch.arange(int(lens.sum()), device=dev) -
                                                        torch.repeat_interleave(torch.cumsum(lens, 0) - lens, lens))
      v = v + W(ing_idx[flat], torch.cumsum(lens, 0) - lens)
    return v
  opt = torch.optim.Adam(params, lr=lr)
  uu = torch.tensor(users, device=dev); ii = torch.tensor(items, device=dev)
  n = len(uu)
  for ep in range(epochs):
    perm = torch.randperm(n, device=dev)
    tot = 0.0
    for s0 in range(0, n, batch):
      idx = perm[s0:s0 + batch]
      u, i = uu[idx], ii[idx]
      j = torch.randint(0, S['n_items'], (len(idx),), device=dev)
      pu, vi, vj = U(u), item_vec(i), item_vec(j)
      x = (pu * (vi - vj)).sum(1) + (b(i) - b(j)).squeeze(1)
      loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (pu.pow(2).sum() + vi.pow(2).sum() + vj.pow(2).sum()) / len(idx)
      opt.zero_grad(); loss.backward(); opt.step()
      tot += loss.item() * len(idx)
    if verbose:
      print('  BPR%s epoch %d loss %.4f' % (' hybrid' if hybrid else '', ep + 1, tot / n), flush=True)
  def score(u, r):
    with torch.no_grad():
      out = []
      for s0 in range(0, len(u), 65536):
        uu_ = torch.tensor(u[s0:s0 + 65536], device=dev); rr_ = torch.tensor(r[s0:s0 + 65536], device=dev)
        out.append(((U(uu_) * item_vec(rr_)).sum(1) + b(rr_).squeeze(1)).cpu().numpy())
      return np.concatenate(out)
  pos = T[te_rows]
  ps = score(pos['u'].values, pos['item'].values)
  out = {'method': 'BPR hybrid (ids + ingredients)' if hybrid else 'BPR matrix factorization (ids only)'}
  for how in ['uniform', 'popular']:
    eu, er = S['eval_neg'][how]
    out['hr10_' + how], out['ndcg10_' + how] = hit_ndcg(pos['u'].values, ps, eu, score(eu, er))
  out['seconds'] = round(time.time() - t)
  if verbose:
    print(out, flush=True)
  return (out, score) if return_scorer else out
