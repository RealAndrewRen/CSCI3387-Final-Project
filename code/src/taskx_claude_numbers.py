# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Claude against our system on the 100 evaluator requests (Task X): per-request feasibility and taste-test hits, with
95% paired bootstrap intervals over requests. Reads results/llm_baseline/ (exp_llm_baseline.py claude + evaluate) and
writes report/generated/fb_taskx_claude.tex.
usage: python taskx_claude_numbers.py"""
import ast, json, os
import numpy as np, pandas as pd
import exp_llm_baseline as E
from taskx import taskx_check, taskx_canonical

B_DIR = E.OUT
reqs = {q['id']: q for q in json.load(open(os.path.join(B_DIR, 'requests.json')))}
ours = {o['id']: o for o in json.load(open(os.path.join(B_DIR, 'ours.json')))}
read = lambda m: {d['id']: d['answer'] for d in map(json.loads, open(os.path.join(B_DIR, 'claude_%s.jsonl' % m), encoding='utf-8'))}
free, rank = read('free'), read('rank')
rules = E.load_rules()
ra, B = E.load_app()
canon = taskx_canonical(B)
raw = pd.read_csv(E.foodcom_file('RAW_recipes.csv'), usecols=['id', 'ingredients']).set_index('id').reindex(B['recipe_ids'])
raw_ingr = lambda r: ast.literal_eval(raw['ingredients'].iloc[r])

rows = []
for i, q in reqs.items():
    if i not in free or i not in rank:
        continue
    lists = {'ours': [(raw_ingr(r), int(B['minutes'][r])) for r in ours[i]['top10']],
             'claude': [(x['ingredients'], x['minutes']) for x in free[i]['recipes'][:10]]}
    rec = {'id': i}
    for s, lst in lists.items():
        c = pd.DataFrame([taskx_check(rules, q, ings, mins, canon) for ings, mins in lst])
        rec[s + '_feas'] = c['feasible'].mean()
        rec[s + '_n'] = len(c)
    cand = ours[i]['candidates']
    nums = [k for k in rank[i]['ranking'] if 1 <= k <= len(cand)]
    order_c = [cand[k - 1] for k in dict.fromkeys(nums)]
    rec['claude_hit'] = q['hidden'] in order_c[:10]
    rec['ours_hit'] = q['hidden'] in ours[i]['ours_on_candidates'][:10]
    rec['pop_hit'] = q['hidden'] in ours[i]['popularity_on_candidates'][:10]
    rows.append(rec)
D = pd.DataFrame(rows)
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(D), len(D)) for _ in range(5000)]
ci = lambda d: np.percentile([d[k].mean() for k in idx], [2.5, 97.5])
fmt = lambda d: '%+.2f [%+.2f, %+.2f]' % ((d.mean(),) + tuple(ci(d)))
mac = {'TcN': str(len(D)),
       'TcFeasOurs': '%.1f' % (100 * D['ours_feas'].mean()), 'TcFeasClaude': '%.1f' % (100 * D['claude_feas'].mean()),
       'TcHrOurs': '%.2f' % D['ours_hit'].mean(), 'TcHrClaude': '%.2f' % D['claude_hit'].mean(),
       'TcHrPop': '%.2f' % D['pop_hit'].mean(),
       'TcHrDiff': fmt(D['claude_hit'].astype(float) - D['ours_hit'].astype(float).values),
       'TcAllFeasClaude': str(int((D['claude_feas'] == 1).sum())), 'TcAllFeasOurs': str(int((D['ours_feas'] == 1).sum()))}
mac['TcFeasDiff'] = '%+.1f [%+.1f, %+.1f]' % ((100 * (D['claude_feas'] - D['ours_feas'])).mean(),
                                              *ci(100 * (D['claude_feas'] - D['ours_feas'])))
out = os.path.join(E.HERE, '..', 'report', 'generated', 'fb_taskx_claude.tex')
with open(out, 'w', encoding='utf-8') as fh:
    for k, v in mac.items():
        fh.write('\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n' % (k, k, v))
print(mac)
