# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Per-user ROC AUC, step 1: new feature groups for every Milestone 2 row (train rows, then test rows, as exp_xgb.py).
  tx_   the recipe's reviews by other users: a review classifier's mean reading (out-of-fold, starless reviews of other
        users included), the share of 4-5 star reviews whose text reads as disliked, how often reviewers changed it
  asp_  complaints (salty, bland, dry, too sweet, ...): the recipe's complaint rate per aspect among other users, and the
        match between what this user complained about in their first 10 reviews and what others complain about here
  ut_   the user's own first 10 reviews: the classifier's reading, its gap to their stars, length, complaints, changes
  ii_   item-item collaborative filtering: adjusted-cosine similarity (other users' ratings) between the candidate and
        each history recipe, weighted by how far the user's rating of that recipe was from their own mean
  mf_   matrix factorization of other users' rating residuals (truncated SVD, 32 factors), user folded in from the first 10
  em_   sentence embeddings (all-MiniLM-L6-v2) of name, description and ingredients: similarity to the user's liked and
        disliked history recipes, a residual-weighted taste vector, and a nearest-neighbour score
  ct_   residual-weighted taste over ingredients and tags (TF-IDF), and the user's residual on the same author
Other users come only from exp_xgb.py's target-free pool (plus starless reviews of users outside the study); the user
only from their first 10 ratings and reviews.
usage: python exp_peruser_feats.py"""
import ctypes, os, re, time
import numpy as np, pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from dev_env import load_env, ROOT

ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)    # no sleep while this runs (released on exit)
WORK = os.path.join(ROOT, 'results', 'dev_work')
OUT, EMB = os.path.join(WORK, 'peruser_features.parquet'), os.path.join(WORK, 'recipe_minilm.npy')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)

ns = load_env()
train, test, UR = ns['train'], ns['test'], ns['user_ratings']
k, n_rec, n_users = ns['k'], ns['n_recipes'], ns['n_users']
pool = ns['pop_ratings'].drop(index=train.index)                 # same target-free pool as exp_xgb.py
assert not pool['user_id'].isin(test['user_id']).any() and not pool.index.isin(test.index).any()
hist = UR[UR['rank'] < k].sort_values(['u', 'rank'])
assert (hist.groupby('u').size() == k).all() and (hist['u'].values[::k] == np.arange(n_users)).all()
rows = pd.concat([train, test])
ru, rr = rows['u'].values, rows['r'].values
auth = pd.factorize(ns['contributor'])[0]
F = pd.DataFrame(index=np.arange(len(rows)))
log('rows %d, pool %d, history %d' % (len(rows), len(pool), len(hist)))

# history as (user, 10) arrays
hr = hist['r'].values.reshape(n_users, k)
hs = hist['rating'].values.reshape(n_users, k).astype(float)
hy = hist['y'].values.reshape(n_users, k)
hres = hs - hs.mean(axis=1, keepdims=True)                       # rating minus the user's own history mean


def rowdot(M, B, a, b, chunk=200000):
    out = np.empty(len(a), np.float32)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = np.asarray(M[a[i:i + chunk]].multiply(B[b[i:i + chunk]]).sum(axis=1)).ravel()
    return out


def shrunk_mean(idx, vals, n_bins, m, prior):
    n = np.bincount(idx, minlength=n_bins).astype(float)
    return (np.bincount(idx, vals, minlength=n_bins) + m * prior) / (n + m), n


# ---------------------------------------------------------------- review text: classifier, complaints, changes
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'))
text = raw['review'].fillna('').astype(str).str.lower()
study_users = set(UR['user_id'])
rrow = ns['recipe_row']
other = raw[(raw['rating'] == 0) & ~raw['user_id'].isin(study_users) & raw['recipe_id'].isin(rrow.index)]
other_r = rrow.loc[other['recipe_id']].values
log('starless reviews by users outside the study: %d' % len(other))

pool_y = (pool['y'].values == 1).astype(int)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300000, sublinear_tf=True, dtype=np.float32)
Xp = vec.fit_transform(text.loc[pool.index].values)
oof = np.zeros(len(pool))
for a, b in GroupKFold(3).split(Xp, pool_y, pool['user_id'].values):
    oof[b] = LogisticRegression(C=4.0, solver='liblinear', class_weight='balanced').fit(Xp[a], pool_y[a]).predict_proba(Xp[b])[:, 1]
taster = LogisticRegression(C=4.0, solver='liblinear', class_weight='balanced').fit(Xp, pool_y)
log('review classifier: out-of-fold ROC AUC %.3f on %d pool reviews' % (roc_auc_score(pool_y, oof), len(pool)))
p_other = taster.predict_proba(vec.transform(text.loc[other.index].values))[:, 1]
p_pool = pd.Series(oof, index=pool.index)
in_pool = hist.index.isin(pool.index)                            # training users' history is in the pool: use out-of-fold
p_hist = np.empty(len(hist))
p_hist[in_pool] = p_pool.loc[hist.index[in_pool]].values
p_hist[~in_pool] = taster.predict_proba(vec.transform(text.loc[hist.index[~in_pool]].values))[:, 1]
del Xp

pool_r = pool['r'].values
all_r, all_p = np.concatenate([pool_r, other_r]), np.concatenate([oof, p_other])
read_r, n_rev = shrunk_mean(all_r, all_p, n_rec, 5, all_p.mean())
F['tx_mean_read'], F['tx_log_reviews'] = read_r[rr], np.log1p(n_rev[rr])
liked = pool['rating'].values >= 4
mixed = (oof[liked] < 0.5).astype(float)
F['tx_mixed_liked'] = shrunk_mean(pool_r[liked], mixed, n_rec, 10, mixed.mean())[0][rr]
disl = ~liked
F['tx_read_of_dislikes'] = shrunk_mean(pool_r[disl], oof[disl], n_rec, 5, oof[disl].mean())[0][rr]

ASPECTS = {
    'salty': r"\b(?:too|very|overly|really|a bit|a little|way too) salty\b|too much salt",
    'bland': r"\bbland\b|tasteless|flavou?rless|\bno flavou?r|lack(?:ed|ing|s)? (?:of )?flavou?r|needed (?:more|some) (?:flavou?r|spice|seasoning|salt)",
    'dry': r"\b(?:too|very|a bit|a little|really|kind of|kinda) dry\b|dried out",
    'sweet': r"\b(?:too|very|overly|way too|a bit|a little) sweet\b|too much sugar",
    'spicy': r"\b(?:too|very|way too) (?:spicy|hot)\b|too much heat",
    'greasy': r"\b(?:greasy|oily)\b",
    'texture': r"\b(?:mushy|soggy|rubbery|gummy|runny|watery|tough|gritty|grainy)\b",
    'rich': r"\btoo (?:rich|heavy|thick|dense)\b",
    'sour': r"\btoo (?:sour|tart|tangy|vinegary|bitter|lemony|acidic)\b",
    'burnt': r"\b(?:burnt|burned|overcooked|over cooked)\b",
    'fail': r"did ?n[o']?t (?:work|turn out|set)|fell apart|disappoint|won'?t (?:be )?mak|will not (?:be )?mak|not worth",
    'time': r"took (?:much |way )?(?:longer|forever)|too (?:long|much work|complicated|time consuming)",
}
MODIFY = r"\bi (?:added|used|omitted|left out|substituted|subbed|replaced|reduced|cut back|doubled|halved|changed|tweaked)\b|instead of|next time i"
need = pd.Index(pool.index).append(other.index).append(hist.index)
T = text.loc[need]
flags = {a: T.str.contains(p, regex=True).values for a, p in list(ASPECTS.items()) + [('modify', MODIFY)]}
log('complaint flags done: ' + ', '.join('%s %.3f' % (a, f[:len(pool)].mean()) for a, f in flags.items()))
n_rev_txt = len(pool) + len(other)
rev_r = np.concatenate([pool_r, other_r])
anyc = np.zeros(len(need), bool)
for a in ASPECTS:
    anyc |= flags[a]
flags['any'] = anyc
u_hist = hist['u'].values
match = np.zeros(len(rows))
for a, f in flags.items():
    fr = f[:n_rev_txt].astype(float)
    base = fr.mean()
    rate = shrunk_mean(rev_r, fr, n_rec, 10, base)[0]
    F['asp_r_' + a] = rate[rr]
    ucnt = np.bincount(u_hist, f[n_rev_txt:].astype(float), minlength=n_users)
    if a in ('any', 'modify'):
        F['ut_' + a] = ucnt[ru]
    else:
        match += ucnt[ru] * (rate[rr] / base - 1)
F['asp_match'] = match
F['asp_match_any'] = F['ut_any'].values * (F['asp_r_any'].values / flags['any'][:n_rev_txt].mean() - 1)
F['asp_match_modify'] = F['ut_modify'].values * (F['asp_r_modify'].values / flags['modify'][:n_rev_txt].mean() - 1)

ph = p_hist.reshape(n_users, k)
words = text.loc[hist.index].str.split().str.len().fillna(0).values.reshape(n_users, k)
excl = text.loc[hist.index].str.contains('!', regex=False).values.reshape(n_users, k)
F['ut_read'] = ph.mean(axis=1)[ru]
F['ut_read_gap'] = (ph.mean(axis=1) - (hy == 1).mean(axis=1))[ru]
F['ut_read_min'] = ph.min(axis=1)[ru]
F['ut_log_words'] = np.log1p(words.mean(axis=1))[ru]
F['ut_excl'] = excl.mean(axis=1)[ru]
log('text features done')

# ---------------------------------------------------------------- item-item CF and matrix factorization
pu = pd.factorize(pool['user_id'])[0]
n_pool = pu.max() + 1
ps = pool['rating'].values.astype(float)
gm = ps.mean()
umean = (np.bincount(pu, ps) + 5 * gm) / (np.bincount(pu) + 5)
C = sparse.csr_matrix((ps - umean[pu], (pool_r, pu)), shape=(n_rec, n_pool))
Cn = normalize(C, norm='l2', axis=1).tocsr()
Bn = sparse.csr_matrix((np.ones(len(ps), np.float32), (pool_r, pu)), shape=(n_rec, n_pool))
pr_, ph_ = np.repeat(rr, k), hr[ru].ravel()
sim = rowdot(Cn, Cn, pr_, ph_).astype(float)
co = rowdot(Bn, Bn, pr_, ph_).astype(float)
s = (sim * co / (co + 10)).reshape(-1, k)
R_, Y_ = hres[ru], hy[ru]
F['ii_pred'] = (s * R_).sum(1) / (np.abs(s).sum(1) + 0.05)
F['ii_sum_abs'] = np.abs(s).sum(1)
F['ii_n_corated'] = (co.reshape(-1, k) > 0).sum(1)
with np.errstate(invalid='ignore'):
    F['ii_sim_liked'] = np.where(Y_ == 1, s, 0).sum(1) / np.maximum((Y_ == 1).sum(1), 1)
    F['ii_sim_disliked'] = np.where((Y_ == -1).any(1), np.where(Y_ == -1, s, 0).sum(1) / np.maximum((Y_ == -1).sum(1), 1), np.nan)
log('item-item CF: %.1f%% of candidate-history pairs share a rater' % (100 * (co > 0).mean()))

bu = np.bincount(pu, ps - gm) / (np.bincount(pu) + 5)
bi = np.bincount(pool_r, ps - gm - bu[pu], minlength=n_rec) / (np.bincount(pool_r, minlength=n_rec) + 10)
Rm = sparse.csr_matrix((ps - gm - bu[pu] - bi[pool_r], (pu, pool_r)), shape=(n_pool, n_rec))
_, sv, Vt = svds(Rm, k=32)
Q = Vt.T * np.sqrt(sv)
bu_h = (hs - gm - bi[hr]).sum(1) / (k + 5)
res_h = hs - gm - bu_h[:, None] - bi[hr]
P = np.zeros((n_users, 32))
lam = 0.5 * np.median((Q[hr.ravel()] ** 2).sum(1))
for u in range(n_users):
    Qh = Q[hr[u]]
    P[u] = np.linalg.solve(Qh.T @ Qh + lam * np.eye(32), Qh.T @ res_h[u])
F['mf_pred'] = (P[ru] * Q[rr]).sum(1)
F['mf_item_bias'] = bi[rr]
F['mf_item_norm'] = np.linalg.norm(Q[rr], axis=1)
F['mf_user_norm'] = np.linalg.norm(P[ru], axis=1)
log('matrix factorization done (32 factors, singular values %.1f-%.1f)' % (sv.min(), sv.max()))

# ---------------------------------------------------------------- sentence embeddings of recipe text
if not os.path.exists(EMB):
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    from sentence_transformers import SentenceTransformer
    rec = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'description', 'ingredients']).set_index('id')
    rec = rec.loc[ns['recipes']['id'].values]
    txt = (rec['name'].fillna('') + '. ' + rec['description'].fillna('').str.slice(0, 300) + ' Ingredients: ' +
           rec['ingredients'].fillna('').str.replace(r"[\[\]']", '', regex=True)).tolist()
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda' if torch.cuda.is_available() else 'cpu')
    model.max_seq_length = 128
    E = model.encode(txt, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    np.save(EMB, E.astype(np.float16))
    del model
    log('embedded %d recipes' % len(txt))
E = np.load(EMB).astype(np.float32)
Eh = E[hr]                                                       # users x 10 x 384
Lu = normalize(np.einsum('uk,ukd->ud', (hy == 1).astype(np.float32), Eh))
Du = normalize(np.einsum('uk,ukd->ud', (hy == -1).astype(np.float32), Eh))
Tu = normalize(np.einsum('uk,ukd->ud', hres.astype(np.float32), Eh))
has_dis = (hy == -1).any(1)
em = {c: np.empty(len(rows), np.float32) for c in ['em_liked', 'em_disliked', 'em_taste', 'em_knn', 'em_max_liked', 'em_max_disliked']}
for i in range(0, len(rows), 10000):
    u, r = ru[i:i + 10000], rr[i:i + 10000]
    e = E[r]
    S = np.einsum('nd,nkd->nk', e, Eh[u])
    w = np.clip(S, 0, None) ** 3
    em['em_liked'][i:i + 10000] = (e * Lu[u]).sum(1)
    em['em_disliked'][i:i + 10000] = np.where(has_dis[u], (e * Du[u]).sum(1), np.nan)
    em['em_taste'][i:i + 10000] = (e * Tu[u]).sum(1)
    em['em_knn'][i:i + 10000] = (w * hres[u]).sum(1) / (w.sum(1) + 1e-3)
    em['em_max_liked'][i:i + 10000] = np.where(hy[u] == 1, S, -1).max(1)
    em['em_max_disliked'][i:i + 10000] = np.where(has_dis[u], np.where(hy[u] == -1, S, -1).max(1), np.nan)
for c, v in em.items():
    F[c] = v
log('embedding features done')

# ---------------------------------------------------------------- residual-weighted ingredient and tag taste, same author
W = sparse.csr_matrix((hres.ravel(), (np.repeat(np.arange(n_users), k), hr.ravel())), shape=(n_users, n_rec))
for name, M in [('ing', ns['ingredients_tfidf']), ('tag', ns['tags_tfidf'])]:
    Mn = normalize(sparse.csr_matrix(M), axis=1).tocsr()
    Tm = normalize(W @ Mn, axis=1).tocsr()
    F['ct_' + name] = rowdot(Tm, Mn, ru, rr)
ha = pd.DataFrame({'u': np.repeat(np.arange(n_users), k), 'a': auth[hr.ravel()], 'res': hres.ravel()})
ga = ha.groupby(['u', 'a'])['res'].agg(['mean', 'size'])
key = pd.MultiIndex.from_arrays([ru, auth[rr]])
F['ct_author_res'] = ga['mean'].reindex(key).values
F['ct_author_n'] = ga['size'].reindex(key).fillna(0).values

F = F.astype(np.float32)
F['_split'] = np.r_[np.repeat('train', len(train)), np.repeat('test', len(test))]
F.to_parquet(OUT)
log('wrote %s: %d features' % (OUT, F.shape[1] - 1))
