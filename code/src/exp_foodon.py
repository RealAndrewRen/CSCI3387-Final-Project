# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Task B1: diet rules from the FoodOn food ontology (Dooley et al. 2018), next to the recommender's word lists.
Each ingredient name (cleaned and original strings) is matched to a FoodOn class by its label or synonyms (whole name,
then shorter and shorter endings: "fresh baby spinach" -> "baby spinach" -> "spinach"); a recipe breaks a group when
an ingredient's class descends from that group's FoodOn classes. Writes the comparison and an audit sample.
usage: python exp_foodon.py [sample | audit LABELS.json]"""
import ast, json, os, re, sys
import numpy as np, pandas as pd
from scipy import sparse
from dev_env import load_env, cells_of, ROOT
import foodon_lib as fl

OWL = r'~\project-data\foodon\foodon.owl'
OUT = os.path.join(ROOT, 'results', 'exp_foodon.json')
SAMPLE = os.path.join(ROOT, 'results', 'foodon_audit_sample.json')

ns = load_env()
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients']).set_index('id')
ns['recipe_text'] = raw.loc[ns['recipes']['id'].values].reset_index()
code = [s for k, s in cells_of('rec_cells.py') if k == 'code']
assert 'diet_words' in code[1]
for src in code[:2]:
    exec(src, ns)
col_name, raw_unique, raw_01, I01 = ns['col_name'], ns['raw_unique'], ns['raw_01'], ns['ingredients_01']
n_rec = ns['n_recipes']

C = fl.load(OWL)
ANC, _ = fl.ancestors(C)
lab = {c: v[0] for c, v in C.items() if v[0]}
by_label = lambda *ls: [c for c, x in lab.items() if x in ls]
by_pattern = lambda p: [c for c, x in lab.items() if re.search(p, x)]
# FoodOn's own "nut food product" is botanical (it holds vanilla beans, soy and canola), so nuts use the culinary nut
# species; meat is any animal food product that is not dairy, egg or honey
ROOTS = {
    'meat': by_label('animal food product', 'piece of animal meat', 'mammalian meat food product', 'poultry meat food product',
                     'processed meat food product', 'fish food product', 'shellfish food product', 'animal seafood product'),
    'dairy': by_label('dairy food product', 'milk or milk based food product', 'cheese food product', 'mammalian milk product',
                      '26490 - milk and dairy products (efsa foodex2)', '27310 - cheese (efsa foodex2)'),
    'egg': by_label('avian egg food product', 'egg food product', 'chicken egg material', 'animal egg',
                    '29480 - eggs and egg products (efsa foodex2)'),
    'honey': by_label('honey food product'),
    'gluten': by_label('wheat food product', 'multi-component wheat food product', 'wheat based bakery food product',
                       'wheat bread food product', 'whole wheat food product', 'barley food product', 'rye food product',
                       'gluten refined food product', 'spelt food product'),
    'nut': by_pattern(r'^(almond|walnut|black walnut|english walnut|pecan|pecan nut|cashew|cashew nut|pistachio|hazelnut|'
                      r'filbert|macadamia|brazil nut|pine nut|chestnut|peanut|hickory nut)( nut)? food product$') +
           by_pattern(r'efsa foodex2\)$') * 0,
}
ROOTS['nut'] += [c for c, x in lab.items() if re.search(r'^\d+ - (tree nuts|peanuts|almonds|walnuts|pecans|hazelnuts|'
                                                           r'cashew nuts|pistachios|macadamias?|brazil nuts)\b.*efsa', x)]
FISH_EGG = set(by_label('fish egg food product'))
print({g: [lab[c] for c in r] for g, r in ROOTS.items()})


def norm(s):
    s = re.sub(r'\(.*?\)', ' ', s.lower())
    s = re.sub(r'\b(food product|raw|fresh|whole|chopped|minced|sliced|diced|ground|dried|frozen|canned|cooked)\b', ' ', s)
    s = re.sub(r'[^a-z ]+', ' ', s)
    return ' '.join(s.split())


def sing(w):
    return re.sub(r'(ies)$', 'y', re.sub(r'(oes|ses|xes|ches|shes)$', lambda m: m.group(1)[:-2], w)) if len(w) > 3 else w


index = {}                                             # name -> the best-connected class with that name
for c, (l, syns, _) in C.items():
    if not l or not c.startswith('FOODON'):
        continue
    for name, kind in [(l, 'label')] + [(s, k) for s, k in syns if k in ('hasExactSynonym', 'hasSynonym')]:
        key = norm(name)
        if key:
            for kk in {key, ' '.join(sing(w) if w.endswith('s') and not w.endswith('ss') else w for w in key.split())}:
                if kk not in index or len(ANC.get(c, ())) > len(ANC.get(index[kk], ())):
                    index[kk] = c


def match(name):
    words = [sing(w) if w.endswith('s') and not w.endswith('ss') else w for w in norm(name).split()]
    for i in range(len(words)):                        # whole name, then shorter endings
        key = ' '.join(words[i:])
        if key in index:
            return index[key], key
    return None, None


def groups_of(cid):
    if cid is None:
        return set()
    a = ANC.get(cid, set()) | {cid}
    out = {g for g, roots in ROOTS.items() if a & set(roots)}
    if 'meat' in out and (out & {'dairy', 'egg', 'honey'}) and not (a & FISH_EGG):
        out.discard('meat')
    if a & FISH_EGG:
        out.discard('egg'); out.add('meat')
    return out


col_match = [match(n) for n in col_name]
raw_match = [match(n) for n in raw_unique]
col_groups = [groups_of(c) for c, _ in col_match]
raw_groups = [groups_of(c) for c, _ in raw_match]
use_raw = np.asarray(raw_01.sum(axis=0)).ravel()
use_col = np.asarray(I01.sum(axis=0)).ravel()
stats = dict(cleaned_names=len(col_name), cleaned_matched=float(np.mean([c is not None for c, _ in col_match])),
             cleaned_matched_uses=float(use_col[[c is not None for c, _ in col_match]].sum() / use_col.sum()),
             original_strings=len(raw_unique), original_matched=float(np.mean([c is not None for c, _ in raw_match])),
             original_matched_uses=float(use_raw[[c is not None for c, _ in raw_match]].sum() / use_raw.sum()))
print(json.dumps(stats, indent=1))

G = list(ns['diet_words'])
fo_col = {g: np.array([g in s for s in col_groups]) for g in G}
fo_raw = {g: np.array([g in s for s in raw_groups]) for g in G}
by = lambda M, mask: np.asarray(M[:, mask].sum(axis=1)).ravel() > 0
rule = {g: by(I01, ns['group_cols'][g]) | by(raw_01, ns['group_raw'][g]) for g in G}
onto = {g: by(I01, fo_col[g]) | by(raw_01, fo_raw[g]) for g in G}
comp = {}
for g in G:
    comp[g] = dict(rules=float(rule[g].mean()), foodon=float(onto[g].mean()), both=float((rule[g] & onto[g]).mean()),
                   only_rules=float((rule[g] & ~onto[g]).mean()), only_foodon=float((onto[g] & ~rule[g]).mean()))
    print('%-6s rules %.3f  FoodOn %.3f  only rules %.3f  only FoodOn %.3f' % (g, comp[g]['rules'], comp[g]['foodon'],
                                                                         comp[g]['only_rules'], comp[g]['only_foodon']))
examples = {g: {'only_foodon': [], 'only_rules': []} for g in G}
for g in G:                                            # which ingredient names cause the disagreements
    for kind, M_a, M_b in [('only_foodon', fo_raw, ns['group_raw']), ('only_rules', ns['group_raw'], fo_raw)]:
        names = np.flatnonzero(M_a[g] & ~M_b[g])
        top = names[np.argsort(-use_raw[names])][:12]
        examples[g][kind] = [(raw_unique[i], lab.get(raw_match[i][0]), int(use_raw[i])) for i in top]

mode = sys.argv[1] if len(sys.argv) > 1 else ''
if mode == 'sample':                                   # 100 random recipes + 100 where the two disagree
    rng = np.random.default_rng(0)
    rnd = rng.choice(n_rec, 100, replace=False)
    dis = np.flatnonzero(np.any([rule[g] != onto[g] for g in G], axis=0))
    dis = rng.choice(np.setdiff1d(dis, rnd), 100, replace=False)
    texts = [[x.lower() for x in ast.literal_eval(s)] for s in ns['recipe_text']['ingredients']]
    sample = [dict(r=int(r), kind=k, name=ns['recipe_text']['name'][r], ingredients=texts[r])
              for k, rows in [('random', rnd), ('disagree', dis)] for r in rows]
    json.dump(sample, open(SAMPLE, 'w'), indent=0)
    print('wrote', SAMPLE)
if mode == 'audit':                                    # labels: {r: "MDEHGN" letters present}
    labels = {int(k): v for k, v in json.load(open(sys.argv[2])).items()}
    sample = json.load(open(SAMPLE))
    letter = dict(meat='M', dairy='D', egg='E', honey='H', gluten='G', nut='N')
    audit = {}
    for kind in ['random', 'disagree']:
        rs = np.array([s['r'] for s in sample if s['kind'] == kind])
        audit[kind] = {}
        for g in G:
            truth = np.array([letter[g] in labels[r] for r in rs])
            row = {}
            for name, pred in [('rules', rule[g][rs]), ('foodon', onto[g][rs]), ('either', rule[g][rs] | onto[g][rs])]:
                tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
                row[name] = dict(tp=tp, fp=fp, fn=fn, correct=float((pred == truth).mean()))
            row['n_true'] = int(truth.sum())
            audit[kind][g] = row
            print(kind, g, row)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res['audit'] = audit
    json.dump(res, open(OUT, 'w'), indent=1)
else:
    json.dump(dict(stats=stats, roots={g: [lab[c] for c in r] for g, r in ROOTS.items()}, comparison=comp,
                   examples=examples), open(OUT, 'w'), indent=1)
    print('wrote', OUT)
