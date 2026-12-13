# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""The recommender on REAL requests: Reddit posts asking what to make with the ingredients someone has (reddit_fetch.py).
  request  the ingredients named in the title and text, read with the app's own ingredient dictionary (2+ needed);
           diet, time and budget from words in the post ("vegetarian", "quick", "$20", "cheap"); default budget $10
  labels   the dishes the top-level comments suggest, found with a dish vocabulary built from Food.com recipe names
           (phrases of 1-3 words that end in a dish word, e.g. "fried rice", "frittata", "chicken soup", used by 25+ recipes)
  hit      a recommended recipe whose name contains a suggested dish (any; of 2+ words; or suggested in 2+ comments);
           DishHit@10 = share of requests with a hit in the top
           10, precision@10 = share of the top 10 that are hits; chance = share of the request's feasible recipes that are
  methods  the app's score without a named-recipe history (popularity as the preference term), pantry use only,
           popularity only, random; and a new one learned from the training posts: P(dish | ingredients), one logistic
           regression per common dish on the request's ingredients, scored for a recipe by the dishes in its name and
           added to the app's score with a weight chosen on validation posts
  split    by time: oldest 70% of posts train, next 15% validation, newest 15% test; bootstrap over test posts
usage: python reddit_eval.py"""
import json, os, re, sys, time, unicodedata, warnings
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_llm_baseline as X

RD = os.path.join(HERE, '..', 'data_external', 'reddit')
OUT = os.path.join(HERE, '..', 'results', 'reddit_eval.json')
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ra, B = X.load_app()
names = pd.Series(B['recipe_name']).astype(str).str.lower()
DISH_HEADS = set('''soup stew curry chili salad pasta casserole frittata omelet omelette quiche stir-fry fry rice tacos taco burrito
burritos enchiladas enchilada quesadillas quesadilla pizza lasagna risotto pie bread muffins pancakes waffles sandwich sandwiches
wrap wraps hash gratin bake noodles ramen dumplings pilaf shakshuka skillet tart tarts cake cookies bars dip sauce pesto
chowder bisque gumbo jambalaya paella meatballs meatloaf burgers burger patties fritters cakes roll rolls biscuits scones
smoothie salsa hummus kebabs skewers bowl bowls tacos nachos sliders frittatas strata souffle crepes galette cobbler crisp
crumble pudding porridge oatmeal granola congee curry stroganoff alfredo carbonara marinara bolognese primavera parmesan
parmigiana piccata marsala teriyaki fajitas tostadas chilaquiles empanadas samosas pakoras dal dhal korma masala tikka
biryani tagine ratatouille minestrone gazpacho slaw coleslaw kugel latkes pierogi gnocchi ravioli tortellini mac
lo-mein chow mein pad thai'''.split())
STOP_ING = {'food', 'meal', 'dinner', 'lunch', 'breakfast', 'recipe', 'recipes', 'dish', 'something', 'stuff', 'things', 'week',
            'fridge', 'pantry', 'freezer', 'leftover', 'leftovers', 'bag', 'can', 'cans', 'box', 'jar', 'pack', 'lot', 'bunch',
            'cup', 'cups', 'pound', 'pounds', 'lb', 'lbs', 'oz', 'half', 'whole', 'fresh', 'frozen', 'dried', 'cooked', 'raw',
            'make', 'cook', 'help', 'ideas', 'idea', 'water', 'salt', 'pepper', 'oil', 'sauce', 'spices', 'seasoning', 'mix',
            'piece', 'pieces', 'stick', 'sticks', 'stock', 'bar', 'bars', 'meat', 'meats', 'condiments', 'seeds', 'snacks',
            'veggies', 'vegetables', 'fruit', 'fruits', 'groceries', 'protein', 'carbs', 'ingredients', 'batch', 'serving',
            'side', 'sides', 'dessert', 'desserts', 'soup', 'salad', 'casserole', 'stew', 'chili', 'curry', 'pie', 'cake', 'dip'}
NOT_HAVE = re.compile(r"(?:other than|besides|except|instead of|not|no|tired of|sick of|like|such as|e\.g\.)\s*$")


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode()      # jalapenos, creme
    return ' '.join(re.sub(r"[^a-z\- ]", ' ', s.lower().replace("'", '')).split())


# ---------------------------------------------------------------- vocabularies
ingr_vocab = set(str(n).lower() for n in B['col_name'])
ingr_vocab |= {norm(k) for k in (B.get('ingr_dict') or {}).keys()} if isinstance(B.get('ingr_dict'), dict) else set()
ingr_vocab = {v for v in ingr_vocab if v and v not in STOP_ING and len(v) > 2}
plural = lambda w: [w, w[:-1]] if w.endswith('s') else [w, w + 's']
cnt = {}
for nm in names.map(norm).values:
    t = nm.split()
    seen = set()
    for n in (1, 2, 3):
        for i in range(len(t) - n + 1):
            g = ' '.join(t[i:i + n])
            if t[i + n - 1] in DISH_HEADS and g not in seen:
                seen.add(g); cnt[g] = cnt.get(g, 0) + 1
dish_vocab = {g for g, c in cnt.items() if c >= 25}
log('ingredient vocabulary %d phrases; dish vocabulary %d phrases (e.g. %s)' % (len(ingr_vocab), len(dish_vocab), sorted(dish_vocab, key=lambda g: -cnt[g])[:15]))


def find_phrases(text, vocab, max_n=4):
    """longest non-overlapping vocabulary phrases in text (plural/singular tolerant on the last word)"""
    t = norm(text).split()
    out, i = [], 0
    while i < len(t):
        hit = None
        for n in range(min(max_n, len(t) - i), 0, -1):
            words = t[i:i + n]
            for last in plural(words[-1]):
                g = ' '.join(words[:-1] + [last])
                if g in vocab:
                    hit = (g, n); break
            if hit:
                break
        if hit:
            out.append(hit[0]); i += hit[1]
        else:
            i += 1
    return out


# ---------------------------------------------------------------- requests and labels
posts = [json.loads(l) for f in sorted(os.listdir(RD)) if f.startswith('posts') and f.endswith('.jsonl') for l in open(os.path.join(RD, f), encoding='utf-8')]
comments = {}
for fname in sorted(f for f in os.listdir(RD) if f.startswith('comments') and f.endswith('.jsonl')):
    for l in open(os.path.join(RD, fname), encoding='utf-8'):
        d = json.loads(l); comments[d['link_id']] = d['comments']
def pantry_of(text):
    """ingredients a post says it has: vocabulary phrases in the title and the first 400 characters of the text, minus
    those right after "other than", "not", "like" ..., minus multi-word dish names, one per ingredient column"""
    out, cols = [], set()
    for sent in re.split(r'[.!?\n]', text):
        low = norm(sent)
        for g in find_phrases(sent, ingr_vocab):
            k = low.find(g)
            if k >= 0 and NOT_HAVE.search(low[:k]):
                continue
            if g in dish_vocab and ' ' in g:
                continue
            c = frozenset(int(j) for j in ra.pantry_matches(B, g))
            if c and not (c & cols):
                out.append(g); cols |= c
    return out


posts = list({p['id']: p for p in posts}.values())
reqs = []
for p in posts:
    body = p.get('selftext') or ''
    if body.strip() in ('[removed]', '[deleted]'):
        body = ''
    text = p['title'] + ' .\n' + body[:400]
    ingr = pantry_of(text)
    if len(ingr) < 1 or len(ingr) > 20:
        continue
    low = text.lower()
    diet = [d for d, pat in [('vegetarian', r'vegetarian|vegan|meatless|no meat'), ('gluten-free', r'gluten[- ]free|celiac|coeliac'),
                             ('dairy-free', r'dairy[- ]free|lactose|no dairy'), ('nut-free', r'nut[- ]free|nut allerg')] if re.search(pat, low)]
    money = re.search(r'\$\s?(\d{1,3})', low)
    budget = float(money.group(1)) if money else (5.0 if re.search(r'\bbroke\b|cheap|budget|no money', low) else 10.0)
    mins = re.search(r'(\d{2,3})\s?(?:min|minutes)', low)
    max_minutes = int(mins.group(1)) if mins else (30 if re.search(r'\bquick\b|\bfast\b|\beasy\b', low) else None)
    dishes = {}
    for c in comments.get(p['id'], []):
        body = c.get('body') or ''
        if body in ('[deleted]', '[removed]'):
            continue
        for g in set(find_phrases(body, dish_vocab, 3)):
            dishes[g] = dishes.get(g, 0) + 1
    if not dishes:
        continue
    reqs.append(dict(id=p['id'], sub=p.get('subreddit'), t=p['created_utc'], title=p['title'], ingredients=ingr, diet=diet,
                     budget=budget, max_minutes=max_minutes, dishes=dishes, n_comments=len(comments.get(p['id'], []))))
reqs.sort(key=lambda q: q['t'])
n = len(reqs)
for i, q in enumerate(reqs):
    q['split'] = 'train' if i < 0.7 * n else ('val' if i < 0.85 * n else 'test')
log('%d posts -> %d requests with 1+ ingredient and 1+ suggested dish (%s); median %d ingredients, %d dishes' % (
    len(posts), n, pd.Series([q['split'] for q in reqs]).value_counts().to_dict(), np.median([len(q['ingredients']) for q in reqs]),
    np.median([len(q['dishes']) for q in reqs])))
json.dump(reqs, open(os.path.join(RD, 'requests_parsed.json'), 'w', encoding='utf-8'), ensure_ascii=False)

# ---------------------------------------------------------------- learned P(dish | ingredients) on training posts
import lightgbm as lgb
from sklearn.model_selection import KFold
tr = [q for q in reqs if q['split'] == 'train']


def xrow(q, ing):
    j = [ing[g] for g in q['ingredients'] if g in ing]
    return sparse.csr_matrix((np.ones(len(j)), (np.zeros(len(j), int), j)), shape=(1, max(len(ing), 1)))


def fit_dish(posts_):
    """one logistic regression per dish suggested in 5+ of these posts, on the posts' ingredient indicators"""
    dn = pd.Series([d for q in posts_ for d in q['dishes']]).value_counts()
    ing = {g: i for i, g in enumerate(sorted({g for q in posts_ for g in q['ingredients']}))}
    X_ = sparse.vstack([xrow(q, ing) for q in posts_]).tocsr()
    ms = {}
    for d in dn[dn >= 5].index:
        y = np.array([d in q['dishes'] for q in posts_], int)
        if 0 < y.sum() < len(y):
            ms[d] = LogisticRegression(C=0.5, max_iter=500).fit(X_, y)
    return ms, ing


def dish_probs(q, bundle):
    ms, ing = bundle
    x = xrow(q, ing)
    return {d: float(m.predict_proba(x)[0, 1]) for d, m in ms.items()}


full = fit_dish(tr)
ALL_D = set(full[0])
name_dishes = [set(find_phrases(nm, ALL_D, 3)) for nm in names.map(norm).values]
log('dish model: %d dishes suggested in 5+ training posts, %d ingredients; %.0f%% of recipes name one of them' % (
    len(full[0]), len(full[1]), 100 * np.mean([bool(x) for x in name_dishes])))
probs = {}
for a, b in KFold(5, shuffle=True, random_state=0).split(tr):                 # out-of-fold for training posts
    bun = fit_dish([tr[i] for i in a])
    for i in b:
        probs[tr[i]['id']] = dish_probs(tr[i], bun)
for q in reqs:
    if q['split'] != 'train':
        probs[q['id']] = dish_probs(q, full)


def hits(q, cand, mode='any'):
    """any suggested dish; 'specific': dishes of 2+ words; 'consensus': dishes suggested in 2+ comments"""
    ds = {'any': list(q['dishes']), 'specific': [d for d in q['dishes'] if ' ' in d],
          'consensus': [d for d, c in q['dishes'].items() if c >= 2]}[mode]
    pats = [re.compile(r'\b%ss?\b' % re.escape(d[:-1] if d.endswith('s') else d)) for d in ds]
    return np.array([any(p.search(norm(names[r])) for p in pats) for r in cand]) if pats else np.zeros(len(cand), bool)


rank_in = lambda v: pd.Series(v).rank(pct=True).values
W = dict(ra.DEFAULT_WEIGHTS)
FEATS = ['pantry', 'expiring', 'cost', 'others', 'popularity', 'dish', 'q_popularity', 'q_dish', 'q_cost', 'minutes', 'n_ingr', 'n_cand']


def score_request(q):
    pantry = {g: None for g in q['ingredients']}
    res = ra.rank_recipes(B, pantry, lambda c: np.zeros(len(c)), budget=q['budget'], diet=q['diet'], max_minutes=q['max_minutes'])
    if not res['feasible']:
        return None
    cand, parts = np.asarray(res['recipes']), res['parts']
    pr = probs[q['id']]
    F = pd.DataFrame({'pantry': parts['pantry'].values, 'expiring': parts['expiring'].values, 'cost': parts['cost'].values,
                      'others': parts['others'].values, 'popularity': np.log1p(B['S']['pop_count'][cand]),
                      'dish': [max((pr.get(d, 0.0) for d in name_dishes[r]), default=0.0) for r in cand],
                      'minutes': np.log1p(np.asarray(B['minutes'])[cand]),
                      'n_ingr': np.asarray(B['ingredients_01'][cand].sum(axis=1)).ravel()})
    F['q_popularity'], F['q_dish'], F['q_cost'], F['n_cand'] = rank_in(F['popularity']), rank_in(F['dish']), rank_in(F['cost']), len(cand)
    F['app'] = W['preference'] * F['q_popularity'] + W['pantry'] * F['pantry'] + W['expiring'] * F['expiring'] \
        - W['cost'] * F['cost'] + W['others'] * F['others']
    F['hit'], F['hit_specific'], F['hit_consensus'] = hits(q, cand), hits(q, cand, 'specific'), hits(q, cand, 'consensus')
    return F


def top_hit(s, hit, k=10):
    top = np.argsort(-np.asarray(s, float), kind='stable')[:k]
    return float(hit[top].any()), float(hit[top].mean())


scored, t = {}, time.time()
by_id = {q['id']: q for q in reqs}
for split in ('train', 'val', 'test'):
    cache = os.path.join(RD, 'scored_%s.parquet' % split)
    if os.path.exists(cache):                  # the feasible sets and features of each request (rerun: delete these)
        C = pd.read_parquet(cache)
        rows = [(by_id[i], F.drop(columns='req').reset_index(drop=True)) for i, F in C.groupby('req', sort=False) if i in by_id]
    else:
        rows = []
        for q in [q for q in reqs if q['split'] == split]:
            F = score_request(q)
            if F is not None and F['hit'].any():
                rows.append((q, F))
        pd.concat([F.assign(req=q['id']) for q, F in rows], ignore_index=True).to_parquet(cache)
    scored[split] = rows
    log('%s: %d requests scored, feasible with a matching recipe (%.0fs)' % (split, len(rows), time.time() - t))

# learned ranker on training posts (hit = name contains a suggested dish), trees chosen on validation posts
rng = np.random.default_rng(0)
parts_ = []
for g, (q, F) in enumerate(scored['train']):
    pos, neg = np.flatnonzero(F['hit'].values), np.flatnonzero(~F['hit'].values)
    keep = np.r_[rng.choice(pos, min(20, len(pos)), replace=False), rng.choice(neg, min(150, len(neg)), replace=False)]
    parts_.append(F.iloc[np.sort(keep)].assign(g=g))
TRR = pd.concat(parts_, ignore_index=True)
LGB = dict(objective='lambdarank', learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=10.0, verbose=-1, n_jobs=16)
rk = lgb.LGBMRanker(n_estimators=600, random_state=0, **LGB).fit(TRR[FEATS], TRR['hit'].astype(int), group=TRR.groupby('g').size().values)
val_n = {n: np.mean([top_hit(rk.predict(F[FEATS], num_iteration=n), F['hit'].values)[0] for q, F in scored['val']])
         for n in (25, 50, 100, 200, 400, 600)}
n_best = max(val_n, key=val_n.get)
WGRID = [0, 0.25, 0.5, 1, 2, 4, 8]
val_w = {w: np.mean([top_hit(F['app'] + w * F['q_dish'], F['hit'].values)[0] for q, F in scored['val']]) for w in WGRID}
w_best = max(val_w, key=val_w.get)
log('validation DishHit@10: ranker trees %s -> %d; dish weight %s -> %s' % (
    {k: round(v, 3) for k, v in val_n.items()}, n_best, {k: round(v, 3) for k, v in val_w.items()}, w_best))
# the app's own weights learned on validation posts: popularity, pantry, cost, community and the dish model, chosen by
# the mean DishHit@10 over the three labels
LABELS = ('hit', 'hit_specific', 'hit_consensus')
def mean_hr(split, w):
    out = []
    for lab in LABELS:
        rows = [(q, F) for q, F in scored[split] if F[lab].any()]
        out.append(np.mean([top_hit(w[0] * F['q_popularity'] + w[1] * F['pantry'] + W['expiring'] * F['expiring'] - w[2] * F['cost']
                                    + w[3] * F['others'] + w[4] * F['q_dish'], F[lab].values)[0] for q, F in rows]))
    return float(np.mean(out))
WG = [(p, pa, c, o, d) for p in (0, 0.5, 1) for pa in (0.5, 1, 2, 4) for c in (0, 0.25, 0.5) for o in (0, 0.5) for d in (0, 0.5, 1, 2)]
val_g = {w: mean_hr('val', w) for w in WG}
w_learn = max(val_g, key=val_g.get)
log('weights learned on validation posts (popularity, pantry, cost, community, dish): %s (mean DishHit@10 %.3f; app default %.3f)' % (
    w_learn, val_g[w_learn], mean_hr('val', (W['preference'], W['pantry'], W['cost'], W['others'], 0))))
gain = pd.Series(rk.booster_.feature_importance('gain'), index=FEATS)
terms = {'random': lambda F: rng.random(len(F)), 'popularity only': lambda F: F['popularity'] + 1e-9 * F['pantry'],
         'pantry use only': lambda F: F['pantry'] + 1e-6 * F['q_popularity'] + 1e-9 * rng.random(len(F)),   # then random
         'app score (no history)': lambda F: F['app'],
         'dish model only': lambda F: F['dish'] + 1e-6 * F['app'],
         'app + dish model (w %.2g)' % w_best: lambda F: F['app'] + w_best * F['q_dish'],
         'learned ranker (%d trees)' % n_best: lambda F: rk.predict(F[FEATS], num_iteration=n_best),
         'app, weights learned %s' % (w_learn,): lambda F: w_learn[0] * F['q_popularity'] + w_learn[1] * F['pantry'] + W['expiring'] * F['expiring']
                                                           - w_learn[2] * F['cost'] + w_learn[3] * F['others'] + w_learn[4] * F['q_dish']}
res = dict(n_posts=len(posts), n_requests=n, n_scored={k: len(v) for k, v in scored.items()}, dish_vocab=len(dish_vocab),
           dish_models=len(full[0]), dish_weight=w_best, ranker_trees=n_best, weights_learned=w_learn, val_weights_learned=val_g[w_learn], val_dish_weight=val_w, val_ranker=val_n,
           ranker_gain=(gain / gain.sum()).round(3).to_dict(), test={})
T = scored['test']
for label in ('hit', 'hit_specific', 'hit_consensus'):
    Tl = [(q, F) for q, F in T if F[label].any()]
    S = {k: [f(F) for q, F in Tl] for k, f in terms.items()}
    H = {k: np.array([top_hit(s, F[label].values) for s, (q, F) in zip(S[k], Tl)]) for k in terms}
    n_ing = np.array([len(q['ingredients']) for q, F in Tl])
    idx = [rng.integers(0, len(Tl), len(Tl)) for _ in range(2000)]
    out = {'requests': len(Tl), 'chance': float(np.mean([F[label].mean() for q, F in Tl])), 'terms': {}}
    for k, h in H.items():
        d = h[:, 0] - H['app score (no history)'][:, 0]
        bs = [d[i].mean() for i in idx]
        out['terms'][k] = {'DishHit@10': float(h[:, 0].mean()), 'precision@10': float(h[:, 1].mean()),
                           'one ingredient': float(h[n_ing == 1, 0].mean()) if (n_ing == 1).any() else None,
                           'two or more': float(h[n_ing >= 2, 0].mean()) if (n_ing >= 2).any() else None,
                           'vs app': [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        log('%-12s %-30s DishHit@10 %.3f (1 ingr %.3f, 2+ %.3f) precision@10 %.3f  vs app %+.3f [%+.3f, %+.3f]' % (
            label, k, h[:, 0].mean(), h[n_ing == 1, 0].mean() if (n_ing == 1).any() else np.nan,
            h[n_ing >= 2, 0].mean() if (n_ing >= 2).any() else np.nan, h[:, 1].mean(), *out['terms'][k]['vs app']))
    log('%s: %d test requests, chance %.3f of feasible recipes match' % (label, len(Tl), out['chance']))
    res['test'][label] = out
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('ranker gain: %s' % res['ranker_gain'])
log('done')
