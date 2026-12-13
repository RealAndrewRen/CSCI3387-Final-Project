# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Table of explanations M4 wrote at test time (exp_m4_reason.py): the first two liked and the first two disliked test
pairs in the saved order, not selected by quality. Writes report/generated/fb_m4_reason_examples.tex.
usage: python m4_reason_examples.py"""
import json, os, re
import pandas as pd
from dev_env import load_env, ROOT

res = json.load(open(os.path.join(ROOT, 'results', 'exp_m4_reason.json'), encoding='utf-8'))
ns = load_env()
import kagglehub
raw = pd.read_csv(os.path.join(kagglehub.dataset_download('shuyangli94/food-com-recipes-and-user-interactions'),
                               'RAW_recipes.csv'), usecols=['id', 'name']).set_index('id')['name']
name_of = lambda r: str(raw.get(int(ns['recipes']['id'].iloc[r]), '?'))
ex = res['examples']
pick = [e for e in ex if e['liked']][:2] + [e for e in ex if not e['liked']][:2]


def tex(s):
    s = re.sub(r'\s+', ' ', s).strip()
    for a, b in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'), ('_', r'\_'),
                 ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]:
        s = s.replace(a, b)
    return s


rows = ['\\begin{tabular}{@{}P{52pt}P{92pt}P{40pt}P{246pt}@{}}', '\\toprule',
        'Outcome & Recipe & $P$(liked) & Explanation written by M4\\\\', '\\midrule']
for e in pick:
    rows.append('%s & %s & %.2f & %s\\\\' % ('liked' if e['liked'] else 'disliked', tex(name_of(e['r'])), e['p'],
                                            tex(e['why']) or '(empty)'))
rows += ['\\bottomrule', '\\end{tabular}']
out = os.path.join(ROOT, 'report', 'generated', 'fb_m4_reason_examples.tex')
open(out, 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
print('of the 40 saved examples: %d empty explanations' % sum(not e['why'].strip() for e in ex))
