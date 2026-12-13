# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (improving the evaluator's budget result). 8% of our recommended recipes failed the evaluator's
budget check. Two fixes, measured separately on the same 100 test requests:
  - the evaluator reads every ingredient string through Food.com's own dictionary (ingr_map) before the text rule, so
    "green onions" counts as the scallion in the pantry and "ice cubes" as a staple; this applies to Claude too;
  - the app prices the original ingredient strings that its cleaned lists dropped (recipe_app.dropped_ingredients),
    and its preference term uses the mix chosen by exp_pref_term.py.
Scores {lists before the fixes, lists after} x {strings read literally, read through the dictionary}, and describes
the budget failures that remain. Needs ours.json (after) and before_fixes_ours.json in ../results/llm_baseline/.
usage: python exp_budget_fix.py    (CPU, a few minutes; writes ../results/exp_budget_fix.json)"""
import ast, collections, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, pandas as pd
import exp_llm_baseline as X
from taskx import taskx_evaluate, taskx_check, taskx_canonical, taskx_uses

rules = X.load_rules()
ra, B = X.load_app()
raw = pd.read_csv(X.foodcom_file('RAW_recipes.csv'), usecols=['id', 'ingredients']).set_index('id').reindex(B['recipe_ids'])
raw_ingr = lambda r: ast.literal_eval(raw['ingredients'].iloc[r])
reqs = json.load(open(os.path.join(X.OUT, 'requests.json')))
lists = {'before': json.load(open(os.path.join(X.OUT, 'before_fixes_ours.json'))),
         'after': json.load(open(os.path.join(X.OUT, 'ours.json')))}
out = {}
for name, ours in lists.items():
    for dictionary in [False, True]:
        table, taste, _ = taskx_evaluate(rules, B, reqs, ours, raw_ingr, use_dictionary=dictionary)
        row = table.loc['our recommender']
        key = '%s, %s' % ('lists ' + name + ' the fixes', 'dictionary' if dictionary else 'literal reading')
        out[key] = {k: float(row[k]) for k in ['feasible', 'within budget', 'within time', 'pantry share used',
                                               'expiring items used', 'diet violations']}
        out[key]['taste HR@10'] = float(taste.loc['our preference term', 'HR@10 among the candidates'])
        print('%-55s feasible %.3f  budget %.3f  pantry %.3f  expiring %.3f  taste %.2f' % (
            key, row['feasible'], row['within budget'], row['pantry share used'], row['expiring items used'],
            out[key]['taste HR@10']))

# what the remaining budget failures are (lists after the fixes, dictionary reading)
canon = taskx_canonical(B)
I01 = B['ingredients_01']
reasons, examples, n_fail, n_all = collections.Counter(), [], 0, 0
for q, o in zip(reqs, lists['after']):
    res_terms = [(t, ra.pantry_matches(B, t), d) for t, d in q['pantry'].items() if len(ra.pantry_matches(B, t))]
    have = B['is_staple'].copy()
    for _, cols, _ in res_terms:
        have[cols] = True
    for r in o['top10']:
        n_all += 1
        c = taskx_check(rules, q, raw_ingr(r), int(B['minutes'][r]), canon)
        if c['within_budget']:
            continue
        n_fail += 1
        cols = I01.indices[I01.indptr[r]:I01.indptr[r + 1]]
        app_cost = float(B['col_price'][[j for j in cols if not have[j]]].sum())
        app_buy = {str(B['col_name'][j]) for j in cols if not have[j]}
        ev_buy = []
        for s in (' '.join(str(x).lower().split()) for x in raw_ingr(r)):
            cs = canon(s)
            staple = s in rules['staples'] or (cs is not None and cs[1]) or re.fullmatch(
                r'(kosher |sea |table )?salt|(fresh |freshly )?(ground )?(black )?pepper|water|.*oil|cooking spray', s)
            if not staple and not any(taskx_uses(t, s) or (cs and taskx_uses(t, cs[0])) for t in q['pantry']):
                ev_buy.append((s, cs[0] if cs else None))
        extra = [s for s, cn in ev_buy if cn not in app_buy]
        if extra:
            reason = 'the evaluator buys an ingredient the app counts as in the pantry'
        elif c['cost'] > app_cost + 1e-6:
            reason = 'same ingredients, but the price rules give the original string a higher price'
        else:
            reason = 'other'
        reasons[reason] += 1
        if len(examples) < 12:
            examples.append({'request': q['id'], 'recipe': str(B['recipe_name'][r]), 'budget': q['budget'],
                             'app cost': round(app_cost, 2), 'evaluator cost': round(c['cost'], 2),
                             'evaluator buys': [s for s, _ in ev_buy], 'app buys': sorted(app_buy), 'reason': reason})
print('remaining budget failures: %d of %d' % (n_fail, n_all), dict(reasons))
for e in examples:
    print(e)
out['remaining failures'] = {'n': n_fail, 'of': n_all, 'reasons': dict(reasons), 'examples': examples}
json.dump(out, open(os.path.join(HERE, '..', 'results', 'exp_budget_fix.json'), 'w'), indent=1, default=float)
