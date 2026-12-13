# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Report tables for the bigger-language-model and other-dataset experiments (exp_bigllm.py, ext_build.py,
ext_choice.py). Reads results/dev_work/bigllm/<run>/result.json and results/ext_*.json; missing runs print as --.
Writes report/generated/bigllm_food.tex, bigllm_ext.tex and bigllm_numbers.tex (macros; names without digits).
usage: ../../.venv/Scripts/python.exe score_bigllm.py   (pandas with parquet support, for the paired run comparisons)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = os.path.join(ROOT, 'results', 'dev_work', 'bigllm')
GEN = os.path.join(ROOT, 'report', 'generated')


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


run = lambda name: load(os.path.join(B, name, 'result.json'))
ext = lambda name: load(os.path.join(ROOT, 'results', 'ext_%s.json' % name))
f3 = lambda x: '--' if x is None else '%.3f' % x
ci = lambda d: '--' if d is None else '%+.3f [%+.3f, %+.3f]' % tuple(d)
macros = {}


def put(name, val):
    assert not any(c.isdigit() for c in name), name
    macros[name] = val


# Food.com, M4's 600 test users
FOOD = [('Qwen3 1.7B, names and ingredients only', 'q17_plain', 'QsPlain'),
        ('Qwen3 1.7B, with the four numbers', 'q17_num', 'QsNum'),
        ('Same, second seed', 'q17_num_s1', 'QsNumSeed'),
        ('Same, all 16,172 Food.com examples twice (as long as the mix below)', 'food2x_q17_num', 'FoodTwo'),
        ('Qwen3 1.7B, + 18,000 rating examples from Yelp, Amazon and Allrecipes', 'mixr_q17_num', 'MixrNum'),
        ('Qwen3 1.7B, + those + 12,000 Instacart and MyFitnessPal examples', 'mixa_q17_num', 'MixaNum')]
ref = run('q17_num') or next((r for r in (run(k) for _, k, _ in FOOD) if r), None)


def pair(a, b):
    """per-user AUC of Food.com run a minus run b on the same test users, with exp_bigllm.py's paired user bootstrap"""
    fa, fb = (os.path.join(B, k, 'test_scores.npy') for k in (a, b))
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return None
    import numpy as np, pandas as pd
    from sklearn.metrics import roc_auc_score
    te = pd.read_parquet(os.path.join(B, 'data.parquet'), columns=['split', 'u', 'y'])
    te = te[te.split == 'test'].reset_index(drop=True)
    def per_user(p):
        d = pd.DataFrame({'u': te.u.values, 'y': te.y.values, 'p': p})
        return pd.Series({u: roc_auc_score(g.y, g.p) for u, g in d.groupby('u') if 0 < g.y.sum() < len(g)})
    d = (per_user(np.load(fa)) - per_user(np.load(fb))).dropna().values
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]


for a, b, mac in [('mixr_q17_num', 'q17_num', 'MixrVsQs'), ('mixa_q17_num', 'mixr_q17_num', 'MixaVsMixr'),
                  ('q17_num_s1', 'q17_num', 'SeedVsQs'), ('food2x_q17_num', 'q17_num', 'FoodTwoVsQs'),
                  ('mixr_q17_num', 'food2x_q17_num', 'MixrVsFoodTwo'), ('mixr_q17_num', 'q17_num_s1', 'MixrVsSeed')]:
    d = pair(a, b)
    if d:
        put('Bl' + mac, ci(d))
        print('%s - %s: %s' % (a, b, ci(d)))
lines = []
if ref:
    for label, key in [('M2: XGBoost', 'M2'), ('XGBoost + content risk (our best)', 'best')]:
        r = ref['ref_' + key]
        lines.append('%s & -- & %s & %s & & \\\\' % (label, f3(r['pooled']), f3(r['per_user'])))
    lines.append('\\midrule')
lines.append('M4 (nanochat, 0.56B), names and ingredients & -- & \\MfourAUC{} & \\MfourPerUser{} & & \\\\')
lines.append('M4 with the four numbers (A4) & -- & 0.734 & 0.623 & & \\\\')
lines.append('\\midrule')
for label, key, mac in FOOD:
    r = run(key)
    if r is None:          # not run (or not finished): left out of the table
        continue
    lines.append('%s & %s & %s & %s & %s & %s\\\\' % (
        label, f3(r['best_val_auc']), f3(r['test_pooled']), f3(r['test_per_user']),
        ci(r['ref_M2']['diff_per_user']), ci(r['ref_best']['diff_per_user'])))
    put('Bl%sVal' % mac, f3(r['best_val_auc']))
    put('Bl%sPooled' % mac, f3(r['test_pooled']))
    put('Bl%sUser' % mac, f3(r['test_per_user']))
    put('Bl%sVsMtwo' % mac, ci(r['ref_M2']['diff_per_user']))
    put('Bl%sVsBest' % mac, ci(r['ref_best']['diff_per_user']))
    put('Bl%sVsBsix' % mac, ci(r['ref_B6-']['diff_per_user']))
    put('Bl%sZero' % mac, f3(r['curve'][0][1]))
    put('Bl%sMin' % mac, '%.0f' % r['minutes'])
open(os.path.join(GEN, 'bigllm_food.tex'), 'w', encoding='utf-8').write(
    '\\begin{tabular}{@{}P{4.2cm}rrrll@{}}\n\\toprule\nModel & Val.\\ AUC & Pooled & Per-user & '
    '$-$ M2 [95\\%] & $-$ best [95\\%]\\\\\n\\midrule\n' + '\n'.join(lines) +
    '\n\\bottomrule\n\\end{tabular}\n')

# other datasets: baselines on all test users, and Qwen3 1.7B on 600 test users
EXT = [('Food.com', None, 'q17_num', 'Food'), ('Amazon grocery', 'amazon', 'amz_q17_num', 'Amz'),
       ('Yelp restaurants', 'yelp', 'yelp_q17_num', 'Yelp'), ('Allrecipes', 'allrecipes', 'allr_q17_num', 'Allr')]
lines = []
for label, e, key, mac in EXT:
    E, r = (ext(e) if e else None), run(key)
    if e and E is None:
        continue
    if E:
        m = E['models']
        part1 = '%.2f & %.0f\\%% & %s & %s & %s' % (E['ratings'] / 1e6, 100 * E['liked_share_all'], f3(m['popularity']['per_user']),
                                              f3(m['XGBoost']['per_user']), ci(E['xgb_minus_pop_per_user']))
        put('Ext%sRatings' % mac, '{:,}'.format(E['ratings']))
        put('Ext%sLiked' % mac, '%.0f' % (100 * E['liked_share_all']))
        put('Ext%sPop' % mac, f3(m['popularity']['per_user']))
        put('Ext%sXgb' % mac, f3(m['XGBoost']['per_user']))
        put('Ext%sXgbVsPop' % mac, ci(E['xgb_minus_pop_per_user']))
    else:
        part1 = '0.89 & 93\\% & 0.625 & 0.637 & --'
    if r:
        xk = 'XGBoost' if 'ref_XGBoost' in r else 'M2'
        part2 = '%s & %s & %s' % (f3(r['ref_' + xk]['per_user']), f3(r['test_per_user']), ci(r['ref_' + xk]['diff_per_user']))
        put('Ext%sLlm' % mac, f3(r['test_per_user']))
        put('Ext%sLlmVsXgb' % mac, ci(r['ref_' + xk]['diff_per_user']))
    else:
        part2 = '-- & -- & --'
    lines.append('%s & %s & %s\\\\' % (label, part1, part2))
for e in ('instacart', 'mfp'):
    E = ext(e)
    if E:
        put('Ext%sExamples' % e.capitalize(), '{:,}'.format(E['examples']))
        put('Ext%sCountAuc' % e.capitalize(), '%.2f' % E['auc_of_shown_count'])
open(os.path.join(GEN, 'bigllm_ext.tex'), 'w', encoding='utf-8').write(
    '\\begin{tabular}{@{}lrrrrlrrl@{}}\n\\toprule\n & & & \\multicolumn{3}{c}{All test users, per-user AUC} & '
    '\\multicolumn{3}{c}{600 test users, per-user AUC}\\\\\n\\cmidrule(lr){4-6}\\cmidrule(l){7-9}\n'
    'Dataset & Ratings (M) & Liked & Popularity & XGBoost & Difference [95\\%] & XGBoost & Qwen3 & '
    'Difference [95\\%]\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
open(os.path.join(GEN, 'bigllm_numbers.tex'), 'w', encoding='utf-8').write(
    ''.join('\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n' % (k, k, v) for k, v in sorted(macros.items())))
print(len(macros), 'macros;', open(os.path.join(GEN, 'bigllm_food.tex')).read())
print(open(os.path.join(GEN, 'bigllm_ext.tex')).read())
