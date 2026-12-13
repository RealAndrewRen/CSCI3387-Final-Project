# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Where is the headroom for per-user ROC AUC? Single-score per-user ROC AUC on TRAINING users with both a like and a
dislike (3,313; test users untouched), for scores that isolate one source of signal:
  1. recipe quality from ratings: the recipe's like rate and its rater-centred mean (each rating minus its rater's mean),
     from the target-free pool (honest) and from every Food.com rating, leaving the row itself out (an oracle that
     also sees later ratings and other users' targets);
  2. taste communities: the rater-centred mean among raters who cook like this user (KMeans on the tag and ingredient
     profile of what each rater rated; the user's profile from the first 10 ratings only), shrunk to the global mean,
     again as an oracle on every rating;
  3. cooking skill x recipe difficulty: difficulty (steps, ingredients, time, demanding techniques) within each third
     of users by the difficulty of their first 10 recipes, and difficulty beyond the hardest recipe they had made.
If even the oracles stay near the models' 0.66-0.67, the remaining per-user signal is not in these sources.
usage: python exp_headroom.py"""
import ast, json, os, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from dev_env import load_env, ROOT

T0 = time.time()
log = lambda *a: print('[%4.0fs]' % (time.time() - T0), *a, flush=True)
OUT = os.path.join(ROOT, 'results', 'exp_headroom.json')
ns = load_env()
train, UR, k, n_rec, n_users = ns['train'], ns['user_ratings'], ns['k'], ns['n_recipes'], ns['n_users']
u, r, y = train['u'].values, train['r'].values, (train['y'].values == 1).astype(int)
hist = UR[UR['rank'] < k].sort_values(['u', 'rank'])
hr = hist['r'].values.reshape(n_users, k)
res = {}


def per_user(u, y, p):
    d = pd.DataFrame({'u': u, 'y': y.astype(float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return (g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))


pu_mean = lambda p, uu=u, yy=y: float(per_user(uu, yy, p).mean())


def centred(uid, rating):
    uf = pd.factorize(uid)[0]
    rating = np.asarray(rating, float)
    um = (np.bincount(uf, rating) + 5 * rating.mean()) / (np.bincount(uf) + 5)
    return rating - um[uf], uf


# ---------------------------------------------------------------- 1. recipe quality from ratings
pool = ns['pop_ratings'].drop(index=train.index)
pc, _ = centred(pool['user_id'].values, pool['rating'].values)
pr, plike = pool['r'].values, (pool['rating'].values >= 4).astype(float)
n_p = np.bincount(pr, minlength=n_rec).astype(float)
res['honest'] = {'like rate': pu_mean(((np.bincount(pr, plike, minlength=n_rec) + 20 * plike.mean()) / (n_p + 20))[r]),
                 'rater-centred mean': pu_mean((np.bincount(pr, pc, minlength=n_rec) / (n_p + 5))[r])}
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'rating'])
raw = raw[(raw['rating'] > 0) & raw['recipe_id'].isin(ns['recipe_row'].index)]
raw['r'] = ns['recipe_row'].loc[raw['recipe_id']].values
c_all, uf = centred(raw['user_id'].values, raw['rating'].values)
like_all = (raw['rating'].values >= 4).astype(float)
pos = raw.index.get_indexer(train.index)
assert (pos >= 0).all()
n_a = np.bincount(raw['r'].values, minlength=n_rec).astype(float)
s_like, s_cen = np.bincount(raw['r'].values, like_all, minlength=n_rec), np.bincount(raw['r'].values, c_all, minlength=n_rec)
q_glob = (s_cen[r] - c_all[pos]) / (n_a[r] - 1 + 10)
res['oracle'] = {'like rate': pu_mean((s_like[r] - like_all[pos] + 20 * like_all.mean()) / (n_a[r] - 1 + 20)),
                 'rater-centred mean': pu_mean(q_glob)}
log('recipe quality, honest:', res['honest'], ' oracle:', res['oracle'])

# ---------------------------------------------------------------- 2. taste communities (oracle)
Tg = normalize(sparse.hstack([sparse.csr_matrix(ns['tags_tfidf']), sparse.csr_matrix(ns['ingredients_tfidf'])]).tocsr())
Z = TruncatedSVD(48, random_state=0).fit_transform(Tg).astype(np.float32)
n_raters = uf.max() + 1
prof = normalize(sparse.csr_matrix((np.ones(len(raw), np.float32), (uf, raw['r'].values)), shape=(n_raters, n_rec)) @ Z)
prof_h = normalize(Z[hr].mean(1))
res['communities'] = {}
for K in (4, 8, 16, 32):
    km = MiniBatchKMeans(K, random_state=0, batch_size=4096, n_init=3).fit(prof)
    cl_r, cl_u = km.labels_, km.predict(prof_h)
    key = cl_r[uf].astype(np.int64) * n_rec + raw['r'].values
    s, n = np.bincount(key, c_all, minlength=K * n_rec), np.bincount(key, minlength=K * n_rec).astype(float)
    kk = cl_u[u].astype(np.int64) * n_rec + r
    own = (cl_r[uf[pos]].astype(np.int64) * n_rec + r) == kk
    s_k, n_k = s[kk] - np.where(own, c_all[pos], 0), n[kk] - own
    res['communities'][K] = pu_mean((s_k + 20 * q_glob) / (n_k + 20))
log('taste communities (oracle, m=20):', res['communities'])

# ---------------------------------------------------------------- 3. skill x difficulty
rec = ns['recipes']
rawr = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'steps']).set_index('id')
steps = rawr.loc[rec['id'].values, 'steps'].fillna('[]').map(lambda s: ' . '.join(ast.literal_eval(s)) if s.startswith('[') else s).str.lower()
TECH = r"candy thermometer|soft ball|hard ball|hard crack|thermometer|temper\b|meringue|souffle|custard|caramel|\byeast\b|\bknead|punch down|proof|fold in|deglaze|roux|emulsif|whisk constantly|water bath|double boiler"
diff = pd.DataFrame({'steps': rec['n_steps'].values.astype(float), 'ingredients': rec['n_ingredients'].values.astype(float),
                     'log minutes': np.log1p(rec['minutes'].clip(0, 10 ** 4).values.astype(float)),
                     'techniques': steps.str.count(TECH).values.astype(float)})
diff['index'] = ((diff - diff.mean()) / diff.std()).sum(axis=1)
res['difficulty'] = {c: pu_mean(-diff[c].values[r]) for c in diff.columns}
H = diff['index'].values[hr]
tert = np.asarray(pd.qcut(H.mean(1), 3, labels=['low', 'mid', 'high']).astype(str))
res['difficulty_by_skill'] = {t: pu_mean(-diff['index'].values[r[tert[u] == t]], u[tert[u] == t], y[tert[u] == t]) for t in ('low', 'mid', 'high')}
stretch = np.maximum(0, diff['index'].values[r] - H.max(1)[u])
res['stretch'] = dict(share=float((stretch > 0).mean()), per_user=pu_mean(-stretch))
log('difficulty:', res['difficulty'], ' by skill:', res['difficulty_by_skill'], ' stretch:', res['stretch'])
res['users'] = int(len(per_user(u, y, np.zeros(len(u)))))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
