# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Extra fine-tuning examples from choice data (no star ratings): Instacart orders or MyFitnessPal food diaries.
Each example shows the first ten distinct items a person bought (or logged) and asks whether they will buy (log) a
new item later. Positives are items they did pick later; negatives are items they never picked, drawn from the same
aisle (Instacart) or in proportion to popularity (MyFitnessPal), so popularity alone does not give the answer away.
6,000 positives and 6,000 negatives from different people, as in M4's balanced fine-tuning set. Only training
rows are written: these data are used to add examples to the Food.com fine-tuning set (exp_bigllm.py --extra-train).
Outputs: results/dev_work/bigllm/ext_<name>.parquet (split train12k) and results/ext_<name>.json (counts).
usage: python -I ext_choice.py instacart|mfp RAW_DIR"""
import glob, json, os, re, sys, time
import numpy as np, pandas as pd

T0 = time.time()
NAME, RAW = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'results', 'dev_work', 'bigllm')
rng = np.random.default_rng(0)
log = lambda *a: print('%5.0fs' % (time.time() - T0), *a, flush=True)
N_PEOPLE, PER = 3000, 2          # 3,000 people x (2 positives + 2 negatives) = 12,000 examples


def find(pattern):
    hits = glob.glob(os.path.join(RAW, '**', pattern), recursive=True)
    assert hits, 'missing ' + pattern
    return hits[0]


if NAME == 'instacart':
    orders = pd.read_csv(find('orders.csv'), usecols=['order_id', 'user_id', 'eval_set', 'order_number'])
    orders = orders[orders.eval_set == 'prior']
    users = rng.choice(orders.user_id.unique(), N_PEOPLE * 2, replace=False)
    op = pd.read_csv(find('order_products__prior.csv'), usecols=['order_id', 'product_id'])
    prod = pd.read_csv(find('products.csv')).set_index('product_id')
    pop = op.product_id.value_counts()
    op = op.merge(orders[orders.user_id.isin(users)], on='order_id').sort_values(['user_id', 'order_number'], kind='stable')
    name = prod['product_name'].to_dict()
    aisle = prod['aisle_id']
    by_aisle = {a: g.index.values for a, g in prod.groupby('aisle_id')}
    seq = {u: g.drop_duplicates('product_id') for u, g in op.groupby('user_id')}
    n_orders = op.groupby('user_id').order_number.max()
    own = op.groupby(['user_id', 'product_id']).size().to_dict()      # the person's own purchases, not "others"
    WHO, VERB, NOUN, LATER = 'An Instacart shopper', 'bought these products in their first orders', 'product', 'buy'
    OTHER_N = lambda u, i: int(pop.get(i, 0) - own.get((u, i), 0))
    OTHER_T = 'Other shoppers bought it %d times.'
    COUNT = lambda u: 'They placed %d orders in total.' % n_orders[u]
    LINE = lambda i: name.get(i, 'unknown')
    POS_OK = lambda i: pop.get(i, 0) >= 50          # positives and negatives both from products many people buy

    def negative(u, pos_item, seen):
        cand = by_aisle[aisle[pos_item]]
        cand = cand[pop.reindex(cand).fillna(0).values >= 50]
        w = pop.reindex(cand).fillna(0).values + 1.0
        for _ in range(20):
            j = rng.choice(cand, p=w / w.sum())
            if j not in seen:
                return j
        return None
elif NAME == 'mfp':
    clean = lambda s: re.sub(r'\s+', ' ', s.rsplit(',', 1)[0]).strip()[:80]
    first = {}           # user -> distinct foods in order of first logging
    days = {}
    counts = {}
    with open(find('mfp-diaries.tsv'), encoding='utf-8') as f:
        for k, line in enumerate(f):
            parts = line.rstrip('\n').split('\t')
            u = parts[0]
            days[u] = days.get(u, 0) + 1
            try:
                meals = json.loads(parts[2])
            except Exception:
                continue
            lst = first.setdefault(u, {})
            for m in meals:
                for d in m.get('dishes', []):
                    n = clean(d.get('name', ''))
                    if n and n not in lst:
                        counts[n] = counts.get(n, 0) + 1        # number of different people who logged it
                        lst[n] = len(lst)
            if k % 100000 == 0:
                log('lines', k)
    pop = pd.Series(counts)
    common = pop[pop >= 20]                      # positives and negatives both from foods 20+ people log
    seq = {u: pd.DataFrame({'product_id': sorted(d, key=d.get)}) for u, d in first.items() if len(d) >= 30}
    users = rng.choice(list(seq), min(N_PEOPLE * 2, len(seq)), replace=False)
    WHO, VERB, NOUN, LATER = 'A MyFitnessPal user', 'logged these foods in their first days', 'food', 'log'
    OTHER_N = lambda u, i: int(pop.get(i, 0) - (1 if i in first[u] else 0))
    OTHER_T = '%d other users logged it.'
    COUNT = lambda u: 'They kept the diary for %d days.' % days[u]
    LINE = lambda i: i
    POS_OK = lambda i: pop.get(i, 0) >= 20
    cw = common.values / common.values.sum()

    def negative(u, pos_item, seen):
        for _ in range(20):
            j = common.index[rng.choice(len(common), p=cw)]
            if j not in seen:
                return j
        return None
else:
    raise SystemExit('unknown dataset ' + NAME)


def question(u, hist, item, numbers):
    q = '%s %s:\n%s' % (WHO, VERB, '\n'.join('- ' + LINE(i) for i in hist))
    if numbers:
        q += '\n' + COUNT(u)
    q += '\n\nNew %s: %s' % (NOUN, LINE(item))
    if numbers:
        q += '\n' + OTHER_T % OTHER_N(u, item)
    return q + '\n\nWill this person %s the new %s later? Answer Yes or No.' % (LATER, NOUN)


rows = []
for u in users:
    if u not in seq:
        continue
    items = list(seq[u]['product_id'].values)
    if len(items) < 10 + PER:
        continue
    hist, later = items[:10], [i for i in items[10:] if POS_OK(i)]
    if len(later) < PER:
        continue
    seen = set(items)
    for p in rng.choice(later, PER, replace=False):
        n = negative(u, p, seen)
        if n is None:
            continue
        for item, y in ((p, 1), (n, 0)):
            rows.append((u, item, y, question(u, hist, item, False), question(u, hist, item, True), OTHER_N(u, item)))
    if len(rows) >= 2 * N_PEOPLE * PER:
        break
D = pd.DataFrame(rows, columns=['u', 'item', 'y', 'q_plain', 'q_num', 'other_n'])
D = D.iloc[rng.permutation(len(D))].reset_index(drop=True)
D['u'] = pd.factorize(D['u'])[0]
D['r'] = pd.factorize(D['item'].astype(str))[0]
D['split'] = 'train12k'
D['y'] = D['y'].astype(np.int8)
D[['split', 'u', 'r', 'y', 'q_plain', 'q_num']].to_parquet(os.path.join(OUT, 'ext_%s.parquet' % NAME), index=False)
from sklearn.metrics import roc_auc_score
res = {'dataset': NAME, 'examples': int(len(D)), 'people': int(D.u.nunique()), 'positive_share': float(D.y.mean()),
       'auc_of_shown_count': float(roc_auc_score(D.y, D.other_n)),   # near 0.5 = the number does not give the answer away
       'minutes': (time.time() - T0) / 60}
json.dump(res, open(os.path.join(ROOT, 'results', 'ext_%s.json' % NAME), 'w'), indent=1)
log(res)
print(D.iloc[0]['q_num'])
