# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""The Food.com liked-vs-disliked task, rebuilt on another rating dataset (Yelp restaurants or Amazon grocery).
Same design as the project: users with at least 11 ratings, each user's first ten ratings (in time order) are the
history and later ratings the targets (at most 30), liked = 4 or 5 stars, users split into fitting / validation /
test. Popularity numbers come only from users outside the sample (the pool), so no target leaks into a feature.
Fits the project's baselines and an XGBoost on M2-style features, scores per-user ROC AUC, and exports M4-style
prompts for exp_bigllm.py (same columns as data.parquet).
Outputs: results/ext_<name>.json (baselines) and results/dev_work/bigllm/ext_<name>.parquet (prompts).
usage: python -I ext_build.py yelp|amazon|allrecipes RAW_DIR [--users 10000]"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score

T0 = time.time()
NAME, RAW = sys.argv[1], sys.argv[2]
N_USERS = int(sys.argv[sys.argv.index('--users') + 1]) if '--users' in sys.argv else 10000
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'results', 'dev_work', 'bigllm')
CACHE = os.path.join(RAW, '_cache')
os.makedirs(CACHE, exist_ok=True)
rng = np.random.default_rng(0)
log = lambda *a: print('%5.0fs' % (time.time() - T0), *a, flush=True)


def find(pattern):
    hits = glob.glob(os.path.join(RAW, '**', pattern), recursive=True)
    assert hits, 'missing ' + pattern
    return hits[0]


# 1. ratings (user, item, rating, t) and item texts
if NAME == 'yelp':
    WHO, THING, VERB, OTHERS = 'A Yelp user', 'restaurants', 'visited', 'Other users'
    cache = os.path.join(CACHE, 'yelp_ratings.parquet')
    biz = pd.read_json(find('yelp_academic_dataset_business.json'), lines=True)
    biz = biz[biz['categories'].fillna('').str.contains(r'\bRestaurants\b|\bFood\b')]
    if not os.path.exists(cache):
        parts = []
        for ch in pd.read_json(find('yelp_academic_dataset_review.json'), lines=True, chunksize=400000,
                               dtype={'stars': 'int8'}):
            ch = ch[['user_id', 'business_id', 'stars', 'date']]
            parts.append(ch[ch['business_id'].isin(biz['business_id'].values)])
            log('reviews read', sum(len(p) for p in parts))
        pd.concat(parts).to_parquet(cache)
    R = pd.read_parquet(cache).rename(columns={'user_id': 'user', 'business_id': 'item', 'stars': 'rating', 'date': 't'})
    R['t'] = pd.to_datetime(R['t'])

    def price(a):
        v = (a or {}).get('RestaurantsPriceRange2') if isinstance(a, dict) else None
        return '$' * int(v) if v and str(v).isdigit() else ''
    cats = biz['categories'].fillna('').map(lambda s: ', '.join([c.strip() for c in s.split(',')
                                                                 if c.strip() not in ('Restaurants', 'Food')][:4]))
    info = pd.DataFrame({'item': biz['business_id'].values, 'name': biz['name'].values, 'cats': cats.values,
                         'extra': (biz['city'] + ', ' + biz['state']).values,
                         'price': [price(a) for a in biz['attributes'].values]}).set_index('item')
    NEW_LINE = lambda it: ('New restaurant: %s\nCategories: %s\nLocation: %s%s' % (
        it['name'], it['cats'], it['extra'], ('\nPrice: ' + it['price']) if it['price'] else ''))
    HIST_LINE = lambda it: '%s (%s)' % (it['name'], it['cats'])
elif NAME == 'allrecipes':               # Gao et al. 2020 core data (the project's second dataset)
    WHO, THING, VERB, OTHERS = 'An Allrecipes user', 'recipes', 'cooked', 'Other users'
    rec = pd.read_csv(find('core-data_recipe.csv'), usecols=['recipe_id', 'recipe_name', 'ingredients'])
    R = pd.concat([pd.read_csv(find(f)) for f in ('core-data-train_rating.csv', 'core-data-valid_rating.csv',
                                                  'core-data-test_rating.csv')], ignore_index=True)
    R = R.rename(columns={'user_id': 'user', 'recipe_id': 'item', 'dateLastModified': 't'})
    R['t'] = pd.to_datetime(R['t'].astype(str).str.strip(), format='ISO8601', utc=True)
    R['rating'] = R['rating'].round().astype('int8')
    ingr = rec['ingredients'].fillna('').map(lambda s: ', '.join([x.strip().lower() for x in s.split('^') if x.strip()][:20]))
    info = pd.DataFrame({'item': rec['recipe_id'].values, 'name': rec['recipe_name'].fillna('').str.lower().values,
                         'cats': ingr.values, 'extra': '', 'price': ''}).set_index('item')
    NEW_LINE = lambda it: 'New recipe: %s\nIngredients: %s' % (it['name'], it['cats'])
    HIST_LINE = lambda it: it['name']
elif NAME == 'amazon':
    WHO, THING, VERB, OTHERS = 'An Amazon shopper', 'grocery products', 'bought', 'Other shoppers'
    R = pd.read_csv(find('Grocery_and_Gourmet_Food.csv')).rename(columns={'user_id': 'user', 'parent_asin': 'item', 'timestamp': 't'})
    R['rating'] = R['rating'].round().astype('int8')
    info = None
else:
    raise SystemExit('unknown dataset ' + NAME)
R = R.sort_values(['user', 't'], kind='stable').drop_duplicates(['user', 'item'], keep='first')
log('%s: %d ratings, %d users, %d items, %.1f%% liked' % (NAME, len(R), R.user.nunique(), R.item.nunique(),
                                                           100 * (R.rating >= 4).mean()))

# 2. sample users with at least 11 ratings; split; pool = everyone else
cnt = R.groupby('user').size()
elig = cnt.index[cnt >= 11].values
users = rng.choice(elig, min(N_USERS, len(elig)), replace=False)
split_of = pd.Series(rng.choice(['fit', 'val', 'test'], len(users), p=[0.6, 0.2, 0.2]), index=users)
S = R[R.user.isin(users)].copy()
pool = R[~R.user.isin(users)]
S['k'] = S.groupby('user').cumcount()
S = S[S.k < 40]
hist, tgt = S[S.k < 10], S[S.k >= 10].copy()
tgt['split'] = split_of.reindex(tgt.user).values
log('eligible users %d, sampled %d; targets %d (%.1f%% liked); pool %d ratings' % (
    len(elig), len(users), len(tgt), 100 * (tgt.rating >= 4).mean(), len(pool)))

if NAME == 'amazon':                      # titles etc. only for the items we need
    need = set(S.item)
    rows = []
    with open(find('meta_Grocery_and_Gourmet_Food.jsonl'), encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            if d.get('parent_asin') in need:
                c = [x for x in (d.get('categories') or []) if x != 'Grocery & Gourmet Food'][:3]
                rows.append((d['parent_asin'], ' '.join(str(d.get('title') or '').split()[:18]),
                             ' > '.join(c) or str(d.get('main_category') or ''), str(d.get('store') or ''),
                             str(d.get('price') or '')))
    info = pd.DataFrame(rows, columns=['item', 'name', 'cats', 'extra', 'price']).set_index('item')
    NEW_LINE = lambda it: 'New product: %s\nCategory: %s%s' % (it['name'], it['cats'] or 'unknown',
                                                               ('\nBrand: ' + it['extra']) if it['extra'] else '')
    HIST_LINE = lambda it: it['name']
info = info[~info.index.duplicated()]
miss = ~S.item.isin(info.index)
log('items without metadata: %d of %d ratings' % (miss.sum(), len(S)))

# 3. features (M2-style): user's history, item popularity in the pool, content similarity to the history
glob_like = (pool.rating >= 4).mean()
P = pool.assign(like=pool.rating >= 4).groupby('item').agg(n=('like', 'size'), likes=('like', 'sum'), mean=('rating', 'mean'))
H = hist.assign(dis=hist.rating <= 3).groupby('user').agg(u_mean=('rating', 'mean'), u_std=('rating', 'std'),
                                                          u_n_dis=('dis', 'sum'), u_min=('rating', 'min'))
items = pd.Index(pd.unique(S.item))
text = info.reindex(items)
txt = (text['name'].fillna('') + ' ' + text['cats'].fillna('') + ' ' + text['extra'].fillna('')).values
V = normalize(TfidfVectorizer(min_df=2, max_features=50000, sublinear_tf=True).fit_transform(txt))
ix = pd.Series(np.arange(len(items)), index=items)
F = tgt[['user', 'item', 'rating', 'split']].reset_index(drop=True)
F = F.join(H, on='user')
pn = P.reindex(F.item)
F['pop_n'] = np.log1p(pn['n'].fillna(0).values)
F['pop_like'] = ((pn['likes'].fillna(0) + 10 * glob_like) / (pn['n'].fillna(0) + 10)).values
F['pop_mean'] = ((pn['mean'].fillna(0) * pn['n'].fillna(0) + 10 * pool.rating.mean()) / (pn['n'].fillna(0) + 10)).values
sim_cols = ['sim_liked', 'sim_disliked', 'sim_max', 'rating_most_sim', 'sim_wavg_rating']
sims = np.zeros((len(F), len(sim_cols)))
hg = {u: g for u, g in hist.groupby('user')}
for u, rows in F.groupby('user').indices.items():
    h = hg[u]
    Hv, Tv = V[ix[h.item].values], V[ix[F.item.values[rows]].values]
    Sm = (Tv @ Hv.T).toarray()
    lk = (h.rating.values >= 4)
    sims[rows, 0] = Sm[:, lk].mean(1) if lk.any() else 0
    sims[rows, 1] = Sm[:, ~lk].mean(1) if (~lk).any() else 0
    sims[rows, 2] = Sm.max(1)
    sims[rows, 3] = h.rating.values[Sm.argmax(1)]
    w = Sm + 1e-6
    sims[rows, 4] = (w * h.rating.values).sum(1) / w.sum(1)
F[sim_cols] = sims
F['y'] = (F.rating >= 4).astype(int)
feats = ['u_mean', 'u_std', 'u_n_dis', 'u_min', 'pop_n', 'pop_like', 'pop_mean'] + sim_cols
log('feature rows %d' % len(F))

# 4. baselines and XGBoost
import xgboost as xgb


def per_user(frame, p):
    d = pd.DataFrame({'u': frame['user'].values, 'y': frame['y'].values, 'p': p})
    return pd.Series({u: roc_auc_score(g['y'], g['p']) for u, g in d.groupby('u') if 0 < g['y'].sum() < len(g)})


def boot(a, b, n=2000):
    d = (a - b).dropna().values
    r = np.random.default_rng(0)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]


fit, val, te = (F[F.split == s] for s in ('fit', 'val', 'test'))
m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                      eval_metric='auc', early_stopping_rounds=100, n_jobs=8, tree_method='hist')
m.fit(fit[feats], fit['y'], eval_set=[(val[feats], val['y'])], verbose=False)
F['p_xgb'] = m.predict_proba(F[feats])[:, 1]
F['p_pop'] = F['pop_like']
fit, val, te = (F[F.split == s] for s in ('fit', 'val', 'test'))
res = {'dataset': NAME, 'ratings': int(len(R)), 'users_eligible': int(len(elig)), 'users_sampled': int(len(users)),
       'targets': {s: int((F.split == s).sum()) for s in ('fit', 'val', 'test')},
       'liked_share_all': float((R.rating >= 4).mean()), 'liked_share_targets': float(F.y.mean()),
       'xgb_trees': int(m.best_iteration), 'models': {}}
pu = {}
for k, p in [('popularity', te['p_pop'].values), ('user mean', te['u_mean'].values),
             ('content similarity', te['sim_liked'].values - te['sim_disliked'].values), ('XGBoost', te['p_xgb'].values)]:
    pu[k] = per_user(te, p)
    res['models'][k] = {'pooled': float(roc_auc_score(te['y'], p)), 'per_user': float(pu[k].mean()), 'users': int(len(pu[k]))}
    log('%-20s pooled %.4f  per-user %.4f (%d users)' % (k, res['models'][k]['pooled'], pu[k].mean(), len(pu[k])))
res['xgb_minus_pop_per_user'] = boot(pu['XGBoost'], pu['popularity'])
imp = pd.Series(m.feature_importances_, index=feats).sort_values(ascending=False)
res['xgb_importance'] = imp.round(4).to_dict()
log('XGBoost - popularity per user: %+.4f [%+.4f, %+.4f]' % tuple(res['xgb_minus_pop_per_user']))

# 5. M4-style prompts (same columns as data.parquet; references p_xgb and p_pop)
hist_text = {u: '\n'.join('- %s: %d stars' % (HIST_LINE(info.loc[i]) if i in info.index else 'unknown', r)
                          for i, r in zip(g.item, g.rating)) for u, g in hg.items()}


def question(row, numbers):
    q = '%s gave these star ratings (1 to 5) to %s they %s:\n%s' % (WHO, THING, VERB, hist_text[row.user])
    if numbers:
        q += '\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (row.u_mean, row.u_n_dis)
    it = info.loc[row.item] if row.item in info.index else {'name': 'unknown', 'cats': '', 'extra': '', 'price': ''}
    q += '\n\n' + NEW_LINE(it)
    if numbers:
        q += '\n%s rated it %d times, and about %d%% of them gave it 4 or 5 stars.' % (
            OTHERS, round(np.expm1(row.pop_n)), round(100 * row.pop_like))
    who, one = {'yelp': ('user', 'restaurant'), 'amazon': ('shopper', 'product'), 'allrecipes': ('user', 'recipe')}[NAME]
    return q + '\n\nWill this %s rate the new %s 4 or 5 stars? Answer Yes or No.' % (who, one)


uid = pd.Series(np.arange(len(users)), index=users)


def frame(rows, split):
    return pd.DataFrame({'split': split, 'u': uid[rows.user].values, 'r': ix[rows.item].values, 'y': rows.y.values.astype(np.int8),
                         'q_plain': [question(r, False) for r in rows.itertuples()],
                         'q_num': [question(r, True) for r in rows.itertuples()],
                         'p_xgb': rows.p_xgb.values, 'p_pop': rows.p_pop.values})


lk, dk = fit[fit.y == 1], fit[fit.y == 0]
out = []
for split, n_half in [('train12k', min(6000, len(dk))), ('trainall', len(dk))]:
    r2 = np.random.default_rng(1)
    rows = pd.concat([lk.iloc[r2.choice(len(lk), min(n_half, len(lk)), replace=False)], dk.iloc[r2.choice(len(dk), n_half, replace=False)]])
    out.append(frame(rows.iloc[r2.permutation(len(rows))], split))
out.append(frame(val.iloc[np.sort(np.random.default_rng(2).choice(len(val), min(3000, len(val)), replace=False))], 'val'))
test_users = np.random.default_rng(3).choice(te.user.unique(), min(600, te.user.nunique()), replace=False)
tt = te[te.user.isin(test_users)]
f = frame(tt, 'test')
f['test_row'] = tt.index.values
out.append(f)
D = pd.concat(out, ignore_index=True)
D['test_row'] = D['test_row'].fillna(-1).astype(int)
D.to_parquet(os.path.join(OUT, 'ext_%s.parquet' % NAME), index=False)
sub = per_user(tt, tt['p_xgb'].values)
res['llm_export'] = {s: int((D.split == s).sum()) for s in D.split.unique()}
res['llm_test_subset'] = {'users': int(len(test_users)), 'xgb_per_user': float(sub.mean()),
                          'pop_per_user': float(per_user(tt, tt['p_pop'].values).mean())}
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(os.path.join(ROOT, 'results', 'ext_%s.json' % NAME), 'w'), indent=1)
log('export', res['llm_export'], 'test subset', res['llm_test_subset'])
print(D[D.split == 'test'].iloc[0]['q_num'])
