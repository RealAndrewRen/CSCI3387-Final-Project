# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A dish model that generalizes across dishes, tested on real requests (Reddit posts; see reddit_eval.py).
The app's dish model is one logistic regression per dish suggested in 5+ training posts (444 of the 979 dishes, 1,655
posts), so a rarer dish gets no model and two similar dishes share nothing. Here every dish and every ingredient is a
sentence embedding (all-MiniLM-L6-v2) of its name, and one shared model scores the dishes for a request:
    logit(d | q) = f(mean and max of the ingredients' embeddings) . (W e_d + r_d) + b_d,source      (softmax over dishes)
It learns from two sources. Food.com pseudo-requests (1-6 random non-staple ingredients of a recipe -> the dishes its name
contains) cover all 979 dishes and need no Reddit data; the Reddit training posts teach which dishes people actually
suggest. Each source has its own dish bias. Food.com requests are only training data: the test is reddit_eval.py's
(the newest 15% of posts, the dishes real commenters suggested), so how the pseudo-requests are built cannot leak into it.
Variants: the old per-dish model (reproduced); Food.com only; Reddit only; both; and old + both averaged. For each, the
app's weights (popularity, pantry, cost, community, dish) are chosen on validation posts with reddit_eval.py's grid.
Test: DishHit@10 for the three labels, paired with the old model over test posts (bootstrap), and a model-only check
(recall of the suggested dishes among all 979).
usage: python exp_dish_embed.py"""
import json, os, re, sys, time, warnings
import numpy as np, pandas as pd
from scipy import sparse
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOTP = os.path.dirname(HERE)
RD = os.path.join(ROOTP, 'data_external', 'reddit')
WORK = os.path.join(ROOTP, 'results', 'dev_work', 'dish_embed')
OUT = os.path.join(ROOTP, 'results', 'exp_dish_embed.json')
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)

# reddit_eval.py's own vocabularies and helpers: its code up to the request parsing, run unchanged
src = open(os.path.join(HERE, 'reddit_eval.py'), encoding='utf-8').read()
head = src.split('# ---------------------------------------------------------------- requests and labels')[0]
RE = {'__file__': os.path.join(HERE, 'reddit_eval.py'), '__name__': 'reddit_eval_head'}
exec(compile(head, 'reddit_eval.py', 'exec'), RE)
ra, B, names, norm, find_phrases = RE['ra'], RE['B'], RE['names'], RE['norm'], RE['find_phrases']
DISH_HEADS, dish_vocab = RE['DISH_HEADS'], RE['dish_vocab']
B.pop('dish_model', None)                       # the bundle's own dish model plays no part here
nnames = names.map(norm).values
DV = sorted(dish_vocab)
dix = {d: i for i, d in enumerate(DV)}
V = len(DV)
reqs = json.load(open(os.path.join(RD, 'requests_parsed.json'), encoding='utf-8'))
for q in reqs:
    q['dishes'] = {d: c for d, c in q['dishes'].items() if d in dix}
tr = [q for q in reqs if q['split'] == 'train']
log('%d requests (%s), %d dishes' % (len(reqs), pd.Series([q['split'] for q in reqs]).value_counts().to_dict(), V))


def hits(q, cand, mode='any'):
    """reddit_eval.py's labels: any suggested dish; 'specific': 2+ words; 'consensus': suggested in 2+ comments"""
    ds = {'any': list(q['dishes']), 'specific': [d for d in q['dishes'] if ' ' in d],
          'consensus': [d for d, c in q['dishes'].items() if c >= 2]}[mode]
    pats = [re.compile(r'\b%ss?\b' % re.escape(d[:-1] if d.endswith('s') else d)) for d in ds]
    return np.array([any(p.search(nnames[r]) for p in pats) for r in cand]) if pats else np.zeros(len(cand), bool)


# every dish phrase (1-3 words ending in a dish word) that a recipe's name contains: Food.com labels and recipe scores
def name_dishes_all(nm):
    t, out = nm.split(), set()
    for n in (1, 2, 3):
        for i in range(len(t) - n + 1):
            g = ' '.join(t[i:i + n])
            if t[i + n - 1] in DISH_HEADS and g in dix:
                out.add(dix[g])
    return sorted(out)


rd = [name_dishes_all(nm) for nm in nnames]
RDM = sparse.csr_matrix((np.ones(sum(map(len, rd)), np.float32), (np.repeat(np.arange(len(rd)), list(map(len, rd))),
                                                                   np.concatenate([np.asarray(x, int) for x in rd]))), shape=(len(rd), V))
log('%.0f%% of recipes name one of the %d dishes' % (100 * np.mean([bool(x) for x in rd]), V))

# ---------------------------------------------------------------- the old model (reddit_eval.py, unchanged)
from sklearn.linear_model import LogisticRegression


def xrow(q, ing):
    j = [ing[g] for g in q['ingredients'] if g in ing]
    return sparse.csr_matrix((np.ones(len(j)), (np.zeros(len(j), int), j)), shape=(1, max(len(ing), 1)))


def fit_dish(posts_):
    dn = pd.Series([d for q in posts_ for d in q['dishes']]).value_counts()
    ing = {g: i for i, g in enumerate(sorted({g for q in posts_ for g in q['ingredients']}))}
    X_ = sparse.vstack([xrow(q, ing) for q in posts_]).tocsr()
    ms = {}
    for d in dn[dn >= 5].index:
        y = np.array([d in q['dishes'] for q in posts_], int)
        if 0 < y.sum() < len(y):
            ms[d] = LogisticRegression(C=0.5, max_iter=500).fit(X_, y)
    return ms, ing


OLD = fit_dish(tr)
ALL_D = set(OLD[0])
old_name = [set(find_phrases(nm, ALL_D, 3)) for nm in nnames]
old_vec = lambda q: np.array([OLD[0][d].predict_proba(xrow(q, OLD[1]))[0, 1] if d in OLD[0] else 0.0 for d in DV])
log('old model: %d dishes have a model' % len(ALL_D))

# ---------------------------------------------------------------- candidate sets (the app's hard filter), cached
rank_in = lambda v: pd.Series(v).rank(pct=True).values
scored = {}
for split in ('val', 'test'):
    cache = os.path.join(WORK, 'cands_%s.parquet' % split)
    if os.path.exists(cache):
        C = pd.read_parquet(cache)
    else:
        parts_ = []
        for q in [q for q in reqs if q['split'] == split]:
            res = ra.rank_recipes(B, {g: None for g in q['ingredients']}, lambda c: np.zeros(len(c)), budget=q['budget'],
                                  diet=q['diet'], max_minutes=q['max_minutes'])
            if not res['feasible']:
                continue
            cand, P = np.asarray(res['recipes']), res['parts']
            F = pd.DataFrame({'r': cand, 'pantry': P['pantry'].values, 'expiring': P['expiring'].values, 'cost': P['cost'].values,
                              'others': P['others'].values, 'popularity': np.log1p(B['S']['pop_count'][cand])})
            F['hit'], F['hit_specific'], F['hit_consensus'] = hits(q, cand), hits(q, cand, 'specific'), hits(q, cand, 'consensus')
            if F['hit'].any():
                parts_.append(F.assign(req=q['id']))
        C = pd.concat(parts_, ignore_index=True)
        C.to_parquet(cache)
    by_id = {q['id']: q for q in reqs}
    scored[split] = [(by_id[i], F.drop(columns='req').reset_index(drop=True)) for i, F in C.groupby('req', sort=False)]
    for q, F in scored[split]:
        F['q_popularity'] = rank_in(F['popularity'])
    log('%s: %d requests with a feasible matching recipe' % (split, len(scored[split])))

# ---------------------------------------------------------------- embeddings
os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(6)
st = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
col_name = [str(c) for c in B['col_name']]
req_ing = sorted({g for q in reqs for g in q['ingredients']})
texts = col_name + req_ing + DV
emb_file = os.path.join(WORK, 'minilm_%d.npy' % len(texts))
if os.path.exists(emb_file):
    E = np.load(emb_file)
else:
    E = st.encode(texts, batch_size=512, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    np.save(emb_file, E)
E_col, E_req, E_dish = E[:len(col_name)], E[len(col_name):len(col_name) + len(req_ing)], E[-V:]
req_ix = {g: i for i, g in enumerate(req_ing)}
log('embedded %d ingredient columns, %d request phrases, %d dishes' % (len(col_name), len(req_ing), V))

# Food.com pseudo-requests: recipes that name a dish, their non-staple ingredient columns
I01 = B['ingredients_01'].tocsr()
stap = np.asarray(B['is_staple'], bool)
fc_rec = [r for r in range(I01.shape[0]) if rd[r] and (~stap[I01.indices[I01.indptr[r]:I01.indptr[r + 1]]]).any()]
fc_ing = [I01.indices[I01.indptr[r]:I01.indptr[r + 1]][~stap[I01.indices[I01.indptr[r]:I01.indptr[r + 1]]]] for r in fc_rec]
k_dist = np.clip([len(q['ingredients']) for q in tr], 1, 6)
log('Food.com pseudo-requests from %d recipes; ingredients per request drawn from the Reddit training posts (median %d)' % (
    len(fc_rec), np.median(k_dist)))


def pad(vecs):
    """list of (n_i, 384) arrays -> mean and max pooled (batch, 768)"""
    return np.stack([np.r_[v.mean(0), v.max(0)] for v in vecs]).astype(np.float32)


def reddit_x(qs):
    return pad([E_req[[req_ix[g] for g in q['ingredients']]] for q in qs])


def reddit_y(qs):
    Y = np.zeros((len(qs), V), np.float32)
    for i, q in enumerate(qs):
        for d in q['dishes']:
            Y[i, dix[d]] = 1
    return Y / np.maximum(Y.sum(1, keepdims=True), 1)


class DishNet(torch.nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.f = torch.nn.Sequential(torch.nn.Linear(768, 256), torch.nn.ReLU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, d))
        self.g = torch.nn.Linear(384, d)
        self.res = torch.nn.Parameter(torch.zeros(V, d))
        self.b_fc = torch.nn.Parameter(torch.zeros(V))
        self.delta = torch.nn.Parameter(torch.zeros(V))      # Reddit bias = Food.com bias + delta
        self.Ed = torch.tensor(E_dish)

    def forward(self, x, reddit):
        G = self.g(self.Ed) + self.res
        return self.f(x) @ G.T + self.b_fc + (self.delta if reddit else 0)

    def penalty(self):
        return 1e-3 * (self.res ** 2).sum() + 1e-3 * (self.delta ** 2).sum()


def ce(logits, Y):
    return -(torch.log_softmax(logits, 1) * Y).sum(1).mean()


va = [q for q in reqs if q['split'] == 'val']
Xtr, Ytr = torch.tensor(reddit_x(tr)), torch.tensor(reddit_y(tr))
Xva, Yva = torch.tensor(reddit_x(va)), torch.tensor(reddit_y(va))


def train(kind, seed, fc_epochs=3, rd_epochs=60, lr=2e-3):
    """kind: 'fc' (Food.com only), 'reddit' (Reddit only), 'both' (pretrain on Food.com, then Reddit mixed with Food.com).
    The number of Reddit epochs is chosen by validation cross-entropy of the suggested dishes."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = DishNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    def fc_batch(n):
        idx = rng.integers(0, len(fc_rec), n)
        vecs = []
        for i in idx:
            ing = fc_ing[i]
            k = min(int(rng.choice(k_dist)), len(ing))
            vecs.append(E_col[rng.choice(ing, k, replace=False)])
        Y = np.zeros((n, V), np.float32)
        for j, i in enumerate(idx):
            Y[j, rd[fc_rec[i]]] = 1
        return torch.tensor(pad(vecs)), torch.tensor(Y / Y.sum(1, keepdims=True))

    hist = {}
    if kind in ('fc', 'both'):
        steps = fc_epochs * len(fc_rec) // 512
        for s in range(steps):
            net.train()
            x, y = fc_batch(512)
            loss = ce(net(x, False), y) + net.penalty()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            hist['after_fc'] = float(ce(net(Xva, kind != 'fc'), Yva))
        if kind == 'fc':
            return net, hist
    best, best_state, best_ep = 1e9, None, 0
    opt = torch.optim.AdamW(net.parameters(), lr=lr if kind == 'reddit' else lr / 2, weight_decay=1e-4)
    for ep in range(rd_epochs):
        net.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(tr), 64):
            b = perm[i:i + 64]
            loss = ce(net(Xtr[b], True), Ytr[b]) + net.penalty()
            if kind == 'both':                                 # keep the Food.com prior from drifting
                x, y = fc_batch(64)
                loss = loss + 0.5 * ce(net(x, False), y)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = float(ce(net(Xva, True), Yva))
        if v < best:
            best, best_ep = v, ep + 1
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    hist.update(best_val_ce=best, best_epoch=best_ep)
    return net, hist


def probs_of(nets, qs, reddit):
    x = torch.tensor(reddit_x(qs))
    for n in nets:
        n.eval()
    with torch.no_grad():
        return np.mean([torch.softmax(n(x, reddit), 1).numpy() for n in nets], axis=0)


TRAIN_INFO, PROBS = {}, {}
everyone = [q for q, F in scored['val']] + [q for q, F in scored['test']]
PROBS['old'] = {q['id']: old_vec(q) for q in everyone}
with torch.no_grad():
    base_ce = float(-(np.log(np.clip(Ytr.numpy().mean(0), 1e-6, None))[None, :] * Yva.numpy()).sum(1).mean())
log('validation cross-entropy of the suggested dishes, Reddit dish frequencies only: %.3f' % base_ce)
for kind in ('fc', 'reddit', 'both'):
    pf = os.path.join(WORK, 'probs_%s.npy' % kind)                 # trained once; delete to retrain
    if os.path.exists(pf) and os.path.exists(pf + '.json'):
        P = np.load(pf)
        TRAIN_INFO.update(json.load(open(pf + '.json')))
        log('  %s: probabilities loaded from cache' % kind)
    else:
        nets, info = [], {}
        for seed in (0, 1, 2):
            net, h = train(kind, seed)
            nets.append(net)
            info['%s_%d' % (kind, seed)] = h
            log('  %s seed %d: %s' % (kind, seed, {k: round(v, 3) for k, v in h.items()}))
        P = probs_of(nets, everyone, kind != 'fc')
        np.save(pf, P)
        json.dump(info, open(pf + '.json', 'w'))
        TRAIN_INFO.update(info)
    PROBS[kind] = {q['id']: P[i] for i, q in enumerate(everyone)}
PROBS['old+both'] = 'mix'


def dish_feature(kind, q, F):
    """the candidate's dish score: its most likely suggested dish (0 if its name has none), as a percentile"""
    if kind == 'old':
        p = PROBS['old'][q['id']]
        s = np.array([max((p[dix[d]] for d in old_name[r]), default=0.0) for r in F['r'].values])
        return rank_in(s)
    if kind == 'old+both':
        return 0.5 * (dish_feature('old', q, F) + dish_feature('both', q, F))
    p = PROBS['old' if kind == 'old_allsub' else kind][q['id']]     # old_allsub: old model, new recipe scoring
    M = RDM[F['r'].values].multiply(p.reshape(1, -1)).tocsr()
    return rank_in(M.max(axis=1).toarray().ravel())


KINDS = ['old', 'old_allsub', 'fc', 'reddit', 'both', 'old+both']
for split in ('val', 'test'):
    for q, F in scored[split]:
        for k in KINDS:
            F['q_dish_' + k] = dish_feature(k, q, F)
    scored[split] = [(q, {c: F[c].values for c in F.columns}) for q, F in scored[split]]     # numpy, for the weight grid
W_EXP = ra.DEFAULT_WEIGHTS['expiring']
LABELS = ('hit', 'hit_specific', 'hit_consensus')
WG = [(p, pa, c, o, d) for p in (0, 0.5, 1) for pa in (0.5, 1, 2, 4) for c in (0, 0.25, 0.5) for o in (0, 0.5) for d in (0, 0.5, 1, 2)]


def app_score(F, w, k):
    return w[0] * F['q_popularity'] + w[1] * F['pantry'] + W_EXP * F['expiring'] - w[2] * F['cost'] + w[3] * F['others'] + w[4] * F['q_dish_' + k]


def top_hit(s, hit, n=10):
    return float(hit[np.argsort(-np.asarray(s, float), kind='stable')[:n]].any())


def mean_hr(split, w, k):
    return float(np.mean([np.mean([top_hit(app_score(F, w, k), F[lab]) for q, F in scored[split] if F[lab].any()]) for lab in LABELS]))


res = dict(n_dishes=V, old_dishes_with_model=len(ALL_D), fc_recipes=len(fc_rec), train_info=TRAIN_INFO, base_val_ce=base_ce,
           weights={}, val={}, test={}, recall={})
for k in KINDS:
    val_g = {w: mean_hr('val', w, k) for w in WG}
    w = max(val_g, key=val_g.get)
    res['weights'][k], res['val'][k] = w, val_g[w]
    log('%-9s weights chosen on validation %s: mean DishHit@10 %.3f' % (k, w, val_g[w]))
rng = np.random.default_rng(0)
for lab in LABELS:
    T = [(q, F) for q, F in scored['test'] if F[lab].any()]
    H = {k: np.array([top_hit(app_score(F, res['weights'][k], k), F[lab]) for q, F in T]) for k in KINDS}
    idx = [rng.integers(0, len(T), len(T)) for _ in range(2000)]
    out = {'requests': len(T)}
    ci = lambda d: [float(d.mean()), float(np.percentile([d[i].mean() for i in idx], 2.5)), float(np.percentile([d[i].mean() for i in idx], 97.5))]
    for k in KINDS:
        out[k] = dict(DishHit10=float(H[k].mean()), vs_old=ci(H[k] - H['old']), vs_old_allsub=ci(H[k] - H['old_allsub']))
        log('test %-13s %-10s DishHit@10 %.3f   vs old %+.3f [%+.3f, %+.3f]   vs old model, new scoring %+.3f [%+.3f, %+.3f]' % (
            lab, k, H[k].mean(), *out[k]['vs_old'], *out[k]['vs_old_allsub']))
    res['test'][lab] = out

# model-only check: where the suggested dishes rank among all 979, on test posts (no candidate sets involved)
test_q = [q for q, F in scored['test']]
for k in ('old', 'fc', 'reddit', 'both'):
    r10, rare = [], []
    for q in test_q:
        p = PROBS[k][q['id']]
        top = set(np.argsort(-p, kind='stable')[:10])
        sug = [dix[d] for d in q['dishes']]
        r10.append(np.mean([s in top for s in sug]))
        rare += [s in top for s in sug if DV[s] not in ALL_D]
    res['recall'][k] = dict(recall10=float(np.mean(r10)), recall10_dishes_without_old_model=float(np.mean(rare)), n_rare=len(rare))
    log('test posts, %-6s: suggested dishes in the model top 10 of %d: %.3f (dishes the old model has no model for: %.3f of %d)' % (
        k, V, np.mean(r10), np.mean(rare), len(rare)))
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
