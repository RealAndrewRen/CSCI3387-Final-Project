# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (tasks C1/E1): three additions to the choice model, each fitted only on data from BEFORE a cutoff
day and tested on choices AFTER it, so that no recipe-level information from the future leaks in:
  1. a SASRec-style transformer trained from scratch on sequences of recipe IDs (next-recipe prediction)
     (Kang & McAuley 2018);
  2. co-choice embeddings: truncated SVD of the user x recipe matrix ("PureSVD", Cremonesi et al. 2010);
  3. recipe topics: NMF on each recipe's ingredients and tags, plus k-means clusters of the topic vectors.
Baseline: the robust choice model (same features, same three kinds of negatives), retrained on the same rows after
the cutoff. Tests: HR@10 against 99 recipes (honest / popularity-matched / all recipes), as in the notebook."""
import json, os, sys, time, math
import numpy as np, pandas as pd, psutil, torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD, NMF
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from dev_env import load_env
import pref_data
from pref_lab import make_split, tfidf
import choice_lab as cl

t0 = time.time(); proc = psutil.Process()
def log(msg):
    print('%-72s %6.0fs  %.2f GB' % (msg, time.time() - t0, proc.memory_info().rss / 1e9), flush=True)

# ---------------------------------------------------------------------------------------------- data, as in the notebook
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values)
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=sub_day)
n_items, E = C['n_items'], C['E']
T = cl.targets(C)
CUT = int(np.median(T.loc[S['is_test'][T['u'].values], 'day']))
cut_date = str(np.datetime64(CUT, 'D'))
log('context ready; cutoff %s (median day of test choices)' % cut_date)

# ---------------------------------------------------------------------------------------------- rows with their ids
def with_ids(u, k, d, r, kind):
    return pd.DataFrame({'u': u, 'rank': k, 'day': d, 'item': r, 'kind': kind})

def training_ids(seed=0):
    P = T[~S['is_test'][T['u'].values] & (T['day'].values >= CUT)]
    rng = np.random.default_rng(seed)
    parts = [with_ids(P['u'].values, P['rank'].values, P['day'].values, P['item'].values, 'chosen')]
    for how, n in [('uniform', 3), ('popular', 3)]:
        nu, nr, nd, keep = cl.sample_negatives_at(C, P['u'].values, P['day'].values, n, rng, how)
        parts.append(with_ids(nu, np.repeat(P['rank'].values, n)[keep], nd, nr, how))
    nu, nr, nd = np.repeat(P['u'].values, 2), rng.integers(0, n_items, len(P) * 2), np.repeat(P['day'].values, 2)
    keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(nu.tolist(), nr.tolist())), bool, len(nu))
    parts.append(with_ids(nu[keep], np.repeat(P['rank'].values, 2)[keep], nd[keep], nr[keep], 'any'))
    return pd.concat(parts, ignore_index=True)

def eval_ids(users_mask, n_pos, seed):
    pos = T[users_mask[T['u'].values] & (T['day'].values >= CUT)]
    pos = pos.sample(min(n_pos, len(pos)), random_state=seed).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = {'pos': pos, 'pos_ids': with_ids(pos['u'].values, pos['rank'].values, pos['day'].values, pos['item'].values, 'chosen'),
           'protocols': {}}
    for proto in ['available', 'available-popular', 'all-recipes']:
        if proto == 'all-recipes':
            u = np.repeat(pos['u'].values, 99); r = rng.integers(0, n_items, len(u)); d = np.repeat(pos['day'].values, 99)
            keep = np.fromiter(((a, b) not in C['rated'] for a, b in zip(u.tolist(), r.tolist())), bool, len(u))
            u, r, d = u[keep], r[keep], d[keep]
        else:
            u, r, d, keep = cl.sample_negatives_at(C, pos['u'].values, pos['day'].values, 99, rng,
                                                   'uniform' if proto == 'available' else 'popular')
        out['protocols'][proto] = {'grp': np.repeat(np.arange(len(pos)), 99)[keep],
                                   'ids': with_ids(u, np.repeat(pos['rank'].values, 99)[keep], d, r, proto)}
    return out

TRi = training_ids()
EVt = eval_ids(S['is_test'], 8000, 1)
EVv = eval_ids(S['is_val'], 3000, 2)
log('rows: %d training (%d chosen), %d test and %d validation choices after the cutoff' % (
    len(TRi), (TRi['kind'] == 'chosen').sum(), len(EVt['pos']), len(EVv['pos'])))

# ---------------------------------------------------------------------------------------------- data before the cutoff
pday = cl.to_day(pool_plus['date'])
pre = pool_plus.loc[pday < CUT, ['user', 'item']].assign(day=pday[pday < CUT])
log('interactions before the cutoff: %d of %d' % (len(pre), len(pool_plus)))

# ---- 2. co-choice embeddings (truncated SVD of the binary user x recipe matrix)
ui = pd.factorize(pre['user'])[0]
X = sparse.csr_matrix((np.ones(len(pre)), (ui, pre['item'].values)), shape=(ui.max() + 1, n_items))
X.data[:] = 1.0
svd = TruncatedSVD(64, algorithm='randomized', n_iter=7, random_state=0).fit(X)
V = (svd.components_.T * svd.singular_values_).astype(np.float64)
svd_known = np.asarray(X.sum(axis=0)).ravel() > 0
VN = normalize(V)
log('SVD: %d users x %d recipes, %d recipes have an embedding' % (X.shape[0], n_items, svd_known.sum()))

# ---- 3. recipe topics (NMF on ingredients + tags of recipes posted before the cutoff) and clusters
content = sparse.hstack([tfidf(data['ingr']), tfidf(data['tags'])]).tocsr()
old = C['avail'] < CUT
nmf = NMF(n_components=30, init='nndsvda', random_state=0, max_iter=300).fit(content[old])
W = nmf.transform(content)
TN = normalize(W)
km = KMeans(n_clusters=50, n_init=3, random_state=0).fit(TN[old])
cluster = km.predict(TN)
log('topics: NMF 30 topics, 50 clusters (fit on %d recipes posted before the cutoff)' % old.sum())

# ---- 1. SASRec-style sequence model, trained from scratch on sequences before the cutoff
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
seen = np.unique(pre['item'].values)
tok_of = np.zeros(n_items, dtype=np.int64); tok_of[seen] = np.arange(2, len(seen) + 2)   # 0 = padding, 1 unused
n_tok = len(seen) + 2
L = 50
srt = pre.sort_values(['user', 'day'], kind='stable')
seqs = [tok_of[g] for g in np.split(srt['item'].values, np.flatnonzero(np.diff(pd.factorize(srt['user'])[0])) + 1) if len(g) >= 2]
wins = []
for s in seqs:                                   # windows of L+1 tokens from the end, overlapping by one
    for end in range(len(s), 1, -L):
        w = s[max(0, end - L - 1):end]
        wins.append(np.r_[np.zeros(L + 1 - len(w), dtype=np.int64), w])
wins = np.stack(wins)
rng = np.random.default_rng(0)
perm = rng.permutation(len(wins)); n_hold = len(wins) // 30
hold, trainw = wins[perm[:n_hold]], wins[perm[n_hold:]]
pop_tok = np.bincount(tok_of[pre['item'].values], minlength=n_tok).astype(np.float64); pop_tok[:2] = 0
pop_p = torch.tensor(pop_tok / pop_tok.sum(), device=dev, dtype=torch.float32)

class SeqRec(torch.nn.Module):
    def __init__(self, n_tok, d=64, L=50, layers=2, heads=2, drop=0.2):
        super().__init__()
        self.d = d
        self.emb = torch.nn.Embedding(n_tok, d, padding_idx=0)
        self.pos = torch.nn.Embedding(L, d)
        layer = torch.nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.drop = torch.nn.Dropout(drop)
        self.register_buffer('causal', torch.triu(torch.full((L, L), float('-inf')), 1))
        for e in (self.emb, self.pos):           # small initial embeddings (PyTorch's default N(0, 1) is far too large
            torch.nn.init.normal_(e.weight, std=0.02)   # for scores that are dot products of embeddings)
        with torch.no_grad():
            self.emb.weight[0].zero_()
    def forward(self, x):
        keep = (x > 0).unsqueeze(-1).float()     # padding positions stay zero (SASRec); causal attention only
        h = (self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))) * keep
        return self.norm(self.enc(self.drop(h), mask=self.causal[:x.shape[1], :x.shape[1]]))

def seq_loss(model, batch, K=1024):
    x, y = batch[:, :-1], batch[:, 1:]
    h = model(x)[y > 0]
    pos = model.emb(y[y > 0])
    neg = torch.cat([torch.randint(2, n_tok, (K // 2,), device=dev), torch.multinomial(pop_p, K // 2, replacement=True)])
    logits = torch.cat([(h * pos).sum(-1, keepdim=True), h @ model.emb(neg).T], 1)
    return torch.nn.functional.cross_entropy(logits, torch.zeros(len(h), dtype=torch.long, device=dev))

def heldout_hr(model, w, n_neg=100):
    """held-out windows: rank of the true LAST recipe among 100 random recipes, from everything before it"""
    g = torch.Generator(device=dev).manual_seed(1)
    hits = []
    with torch.no_grad():
        for i in range(0, len(w), 1024):
            b = w[i:i + 1024]
            h = model(b[:, :-1])[:, -1]
            cand = torch.cat([b[:, -1:], torch.randint(2, n_tok, (len(b), n_neg), device=dev, generator=g)], 1)
            s = (h.unsqueeze(1) * model.emb(cand)).sum(-1)
            hits.append(((s[:, 1:] >= s[:, :1]).sum(1) < 10).float().cpu())
    return float(torch.cat(hits).mean())

torch.manual_seed(0)
model = SeqRec(n_tok, L=L).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
tw, hw = torch.tensor(trainw, device=dev), torch.tensor(hold, device=dev)
best, best_state, curve = -1, None, []
for epoch in range(60):
    model.train()
    order = torch.randperm(len(tw), device=dev)
    tl = []
    for i in range(0, len(tw), 256):
        loss = seq_loss(model, tw[order[i:i + 256]])
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    model.eval()
    with torch.no_grad():
        torch.manual_seed(1)
        hl = float(np.mean([seq_loss(model, hw[i:i + 512]).item() for i in range(0, len(hw), 512)]))
    hr = heldout_hr(model, hw)
    curve.append((float(np.mean(tl)), hl, hr))
    print('  epoch %2d  train loss %.3f  held-out loss %.3f  held-out HR@10 (vs 100 random) %.3f' % (epoch + 1, *curve[-1]), flush=True)
    if hr > best:
        best, best_state, best_epoch = hr, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch
    elif epoch - best_epoch >= 4:
        break
model.load_state_dict(best_state); model.eval()
log('sequence model: %d recipes, %d windows, best held-out HR@10 %.3f after %d epochs (chance 0.10)' % (
    len(seen), len(wins), best, best_epoch + 1))

E_items = E['item'].values
def moment_vectors(u, k):
    """the sequence model's output after each user's earlier recipes (own ratings before rank k; recipes it never
    saw are skipped), one per unique (user, rank)"""
    key = u.astype(np.int64) * 1000 + k
    uniq, inv = np.unique(key, return_inverse=True)
    uu, kk = uniq // 1000, uniq % 1000
    f = C['first_row'][uu]
    X = np.zeros((len(uniq), L), dtype=np.int64)
    for i, (a, b) in enumerate(zip(f, f + kk)):
        t = tok_of[E_items[a:b]]; t = t[t > 0][-L:]
        if len(t):
            X[i, L - len(t):] = t
    H = np.zeros((len(uniq), model.d), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(uniq), 2048):
            H[i:i + 2048] = model(torch.tensor(X[i:i + 2048], device=dev))[:, -1].float().cpu().numpy()
    has = (X > 0).any(axis=1)
    return H[inv], has[inv]

emb_w = model.emb.weight.detach().float().cpu().numpy()

# ---------------------------------------------------------------------------------------------- the new features
fr = C['first_row']
def cum(vals):
    return np.vstack([np.zeros((1, vals.shape[1])), np.cumsum(vals, axis=0)])
cumV = cum(VN[E_items])
cumT, cumTL = cum(TN[E_items]), cum(TN[E_items] * E['y'].values[:, None])
cumK = cum(np.eye(50)[cluster[E_items]])

def cos_rows(P, Q):
    n = np.linalg.norm(P, axis=1) * np.linalg.norm(Q, axis=1)
    return np.where(n > 0, (P * Q).sum(axis=1) / np.where(n > 0, n, 1), 0.0)

def extra_features(ids, chunk=300000):
    out = []
    for c0 in range(0, len(ids), chunk):
        b = ids.iloc[c0:c0 + chunk]
        u, k, r = b['u'].values, b['rank'].values, b['item'].values
        f, f3 = fr[u], fr[u] + np.maximum(k - 3, 0)
        H, has = moment_vectors(u, k)
        known = tok_of[r] > 0
        seq = np.where(known & has, (H * emb_w[tok_of[r]]).sum(axis=1), np.nan)
        out.append(pd.DataFrame({
            'svd_sim_hist': cos_rows(cumV[f + k] - cumV[f], VN[r]), 'svd_sim_last3': cos_rows(cumV[f + k] - cumV[f3], VN[r]),
            'svd_known': svd_known[r].astype(float),
            'topic_sim_hist': cos_rows(cumT[f + k] - cumT[f], TN[r]), 'topic_sim_like': cos_rows(cumTL[f + k] - cumTL[f], TN[r]),
            'topic_sim_last3': cos_rows(cumT[f + k] - cumT[f3], TN[r]),
            'cluster_share': (cumK[f + k, cluster[r]] - cumK[f, cluster[r]]) / np.maximum(k, 1),
            'seq_score': seq, 'seq_known': known.astype(float)}, index=b.index))
    return pd.concat(out).astype(np.float32)

def full_features(ids):
    base = cl.choice_features(C, ids['u'].values, ids['rank'].values, ids['day'].values, ids['item'].values)
    return pd.concat([base.reset_index(drop=True), extra_features(ids.reset_index(drop=True))], axis=1)

TR = {'X': full_features(TRi), 'y': (TRi['kind'] == 'chosen').astype(int).values, 'kind': TRi['kind'].values,
      'val': S['is_val'][TRi['u'].values]}
log('training features %d x %d' % TR['X'].shape)
for EV in (EVt, EVv):
    EV['Xp'] = full_features(EV['pos_ids'])
    for P in EV['protocols'].values():
        P['Xn'] = full_features(P['ids'])
log('evaluation features')

# ---------------------------------------------------------------------------------------------- models
honest = [c for c in cl.choice_features(C, [0], [10], [CUT], [0]).columns if c not in cl.LATER_DATA]
SVDF, TOPF, SEQF = ['svd_sim_hist', 'svd_sim_last3', 'svd_known'], ['topic_sim_hist', 'topic_sim_like', 'topic_sim_last3', 'cluster_share'], ['seq_score', 'seq_known']
variants = {'robust choice model (baseline)': honest, '+ co-choice embeddings (SVD)': honest + SVDF,
            '+ recipe topics and clusters': honest + TOPF, '+ sequence model score': honest + SEQF,
            '+ all three': honest + SVDF + TOPF + SEQF}
NEG = ('uniform', 'popular', 'any')
models = {}
for name, cols in variants.items():
    models[name] = cl.fit_choice(TR, cols, NEG)
    log('fit %s (%d trees)' % (name, models[name].best_iteration + 1))
scorers = {'popularity so far': lambda X: X['t_pop_past_log'].values,
           'co-choice similarity alone': lambda X: X['svd_sim_hist'].values,
           'topic similarity alone': lambda X: X['topic_sim_hist'].values,
           'sequence model alone': lambda X: np.nan_to_num(X['seq_score'].values, nan=-1e9)}
scorers.update({n: cl.model_scorer(m) for n, m in models.items()})

pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
val = cl.evaluate(EVv, scorers, n_boot=50, segments=False)
vp = val.pivot(index='model', columns='test', values='HR@10'); vp['average'] = vp.mean(axis=1)
print('VALIDATION users, choices after %s (HR@10):\n%s' % (cut_date, vp.round(3).to_string()), flush=True)
test = cl.evaluate(EVt, scorers)
tp = test.pivot(index='model', columns='test', values='HR@10'); tp['average'] = tp.mean(axis=1)
print('TEST users, choices after %s (HR@10):\n%s' % (cut_date, tp.round(3).to_string()), flush=True)
print(test[test['test'] == 'available'].drop(columns=['test']).set_index('model').round(3).to_string(), flush=True)

# paired user-level bootstrap: each variant minus the baseline, HR@10 averaged over the three tests
uniq, inv = np.unique(EVt['pos']['u'].values, return_inverse=True)
def per_pos(name):
    f = scorers[name]; sp = f(EVt['Xp'])
    return np.mean([cl.hits(sp, P['grp'], f(P['Xn']))[0] for P in EVt['protocols'].values()], axis=0)
base = per_pos('robust choice model (baseline)')
rngb = np.random.default_rng(0); boots = [rngb.integers(0, len(uniq), len(uniq)) for _ in range(500)]
cnt = np.bincount(inv)
diffs = {}
for name in list(variants)[1:]:
    dlt = np.bincount(inv, weights=per_pos(name) - base)
    bs = [dlt[b].sum() / cnt[b].sum() for b in boots]
    diffs[name] = {'gain': float((per_pos(name) - base).mean()), 'low': float(np.percentile(bs, 2.5)), 'high': float(np.percentile(bs, 97.5))}
print('gain over the baseline (average HR@10 of the three tests, 95%% interval):\n%s' % pd.DataFrame(diffs).T.round(4).to_string(), flush=True)
cover = {'test choices whose recipe the sequence model knows': float(EVt['Xp']['seq_known'].mean()),
         'test choices whose recipe has a co-choice embedding': float(EVt['Xp']['svd_known'].mean())}
print(cover, flush=True)
imp = pd.Series(models['+ all three'].get_booster().get_score(importance_type='gain')).sort_values(ascending=False)
print('top features of "+ all three" (gain):\n' + imp.head(15).round(1).to_string(), flush=True)
json.dump({'cutoff': cut_date, 'val': val.to_dict('records'), 'test': test.to_dict('records'), 'gain': diffs, 'coverage': cover,
           'seq_curve': curve, 'seq_best_epoch': best_epoch + 1, 'importance': imp.head(25).to_dict()},
          open('../results/exp_seq.json', 'w'), indent=1, default=float)
log('done')
