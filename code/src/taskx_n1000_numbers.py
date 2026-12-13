# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Macros for the 1,000-request run of the evaluator (Task X): summary shares and HR@10 of the preference term against
popularity, with 95% bootstrap intervals over requests. Reads results/llm_baseline/n1000_*.json (exp_llm_baseline.py
--tag n1000) and writes report/generated/fb_taskx.tex.
usage: python taskx_n1000_numbers.py"""
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
B = os.path.join(ROOT, 'results', 'llm_baseline')
S = json.load(open(os.path.join(B, 'n1000_summary.json'), encoding='utf-8'))
ours = json.load(open(os.path.join(B, 'n1000_ours.json'), encoding='utf-8'))
reqs = {r['id']: r for r in json.load(open(os.path.join(B, 'n1000_requests.json'), encoding='utf-8'))}
print('keys of one result:', [k for k in ours[0] if not isinstance(ours[0][k], list) or len(ours[0][k]) < 5],
      [k for k in ours[0] if isinstance(ours[0][k], list)])
hit = lambda ranking, hidden: hidden in ranking[:10]
h_ours = np.array([hit(o['ours_on_candidates'], reqs[o['id']]['hidden']) for o in ours], float)
pop_key = [k for k in ours[0] if k.startswith('pop')]
h_pop = np.array([hit(o[pop_key[0]], reqs[o['id']]['hidden']) for o in ours], float) if pop_key else None
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(ours), len(ours)) for _ in range(2000)]
mac = {}
L = S['lists'][0]
mac['TxN'] = '1{,}000'
mac['TxFeas'] = '%.1f' % (100 * L['feasible'])
mac['TxDiet'] = '%d' % round(L['diet violations'])
mac['TxBudget'] = '%.1f' % (100 * L['within budget'])
mac['TxTime'] = '%.1f' % (100 * L['within time'])
mac['TxPantry'] = '%.0f' % (100 * L['pantry share used'])
mac['TxSoon'] = '%.0f' % (100 * L['expiring items used'])
mac['TxDietN'] = '%d' % sum(1 for r in reqs.values() if r['diet'])
mac['TxHrOurs'] = '%.3f' % h_ours.mean()
if h_pop is not None:
    d = h_ours - h_pop
    ci = np.percentile([d[i].mean() for i in idx], [2.5, 97.5])
    mac['TxHrPop'] = '%.3f' % h_pop.mean()
    mac['TxHrDiff'] = '%+.3f [%+.3f, %+.3f]' % (d.mean(), ci[0], ci[1])
feas = np.array([o['feasible'] for o in ours])
mac['TxFeasCand'] = '%d' % np.median(feas)
with open(os.path.join(ROOT, 'report', 'generated', 'fb_taskx.tex'), 'w', encoding='utf-8') as fh:
    for k, v in mac.items():
        fh.write('\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n' % (k, k, v))
print(mac)
