# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Main results tables after the Milestone 3 feedback: every method on the full test set and on M4's 600-user subset.
Scores what has saved test predictions (M2, M3 variants, the improved XGBoost and content risk, B6 Claude) and reads
the rest from their result files (B5 Gemini and Claude, M4 reasoning) or from the team's saved comparison (B1-B4, M1).
Writes report/generated/fb_numbers.tex, fb_main_full.tex and fb_main_m4.tex. Missing results print as --.
usage: python score_main.py"""
import json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dev_env import load_env, ROOT

GEN = os.path.join(ROOT, 'report', 'generated')
WORK = os.path.join(ROOT, 'results', 'dev_work')
CLAUDE_DIR = os.path.join(ROOT, '..', 'claude_single_prompt')
ns = load_env()
test = ns['test']
y = (test['y'].values == 1).astype(int)
u = test['u'].values
sub_users = np.random.default_rng(0).choice(np.unique(u), 600, replace=False)
sub = np.isin(u, sub_users)


def per_user_table(uu, yy, pp):
    """per-user AUC for every user with both classes"""
    out = {}
    df = pd.DataFrame(dict(u=uu, y=yy, p=pp))
    for k, g in df.groupby('u'):
        if 0 < g['y'].sum() < len(g):
            out[k] = roc_auc_score(g['y'], g['p'])
    return pd.Series(out)


def boot_diff(pu_a, pu_b, n=2000, seed=0):
    d = (pu_a - pu_b).dropna().values
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(bs, [2.5, 97.5])


def score(p, mask):
    return dict(pooled=roc_auc_score(y[mask], p[mask]), pu=per_user_table(u[mask], y[mask], p[mask]))


# predictions we have for every test row
preds = {'M2': ns['test_prob']}
m3 = json.load(open(os.path.join(ROOT, 'results', 'exp_m3.json')))
best_m3 = max(m3, key=lambda n: m3[n]['test']['best validation ROC AUC'])
for name, key in [('milestone3', 'M3'), (best_m3, 'M3+')]:
    f = os.path.join(WORK, 'm3_test_prob_%s.npy' % name)
    if os.path.exists(f):
        preds[key] = np.load(f)
risk = np.load(os.path.join(WORK, 'risk_test_preds.npy'))      # rows: base, base_risk, all, all_risk, cat, cat_risk
preds['XGB+'], preds['XGB+risk'] = risk[0], risk[1]
for fname, key in [('predictions.csv', 'B6'), ('predictions_no_target_rows.csv', 'B6-')]:
    f = os.path.join(CLAUDE_DIR, fname)
    if os.path.exists(f):
        c = pd.read_csv(f)
        col = [k for k in c.columns if k != 'row_id'][0]
        p = np.full(len(test), np.nan)
        p[c['row_id'].values] = c[col].values
        if np.isnan(p).any():
            print('Claude predictions missing for %d rows; filled with the median' % np.isnan(p).sum())
            p[np.isnan(p)] = np.nanmedian(p)
        preds[key] = p
if 'XGB+risk' in preds and 'B6-' in preds:     # fixed 50/50 average of test-set ranks, scored once (also exp_blend_b6.py)
    from scipy.stats import rankdata
    rk = lambda p: rankdata(p) / len(p)
    preds['AVG'] = (rk(preds['XGB+risk']) + rk(preds['B6-'])) / 2

full = {k: score(p, np.ones(len(y), bool)) for k, p in preds.items()}
part = {k: score(p, sub) for k, p in preds.items()}
f = os.path.join(WORK, 'm4_reason_test_prob.npy')        # M4 trained to explain: rows direct, explain; subset rows only
if os.path.exists(f):
    for key, row in zip(('M4r', 'M4re'), np.load(f)):
        p = np.full(len(y), np.nan)
        p[sub] = row
        part[key] = score(p, sub)
for k in preds:
    print('%-9s full %.4f / %.4f   subset %.4f / %.4f' % (k, full[k]['pooled'], full[k]['pu'].mean(), part[k]['pooled'],
                                                         part[k]['pu'].mean()))

fmt = lambda x: '--' if x is None else '%.3f' % x
ci = lambda d: '--' if d is None else '%+.3f [%+.3f, %+.3f]' % (d[0], d[1][0], d[1][1])


def diff_vs_m2(table, k):
    if k not in table or k == 'M2':
        return None
    return boot_diff(table[k]['pu'], table['M2']['pu'])


# full test set
AVG_LABEL = 'XGBoost + content risk, averaged with B6'
TEAM_FULL = {'B1': (0.5000, 0.5000), 'B2': (0.6142, 0.6254), 'B3': (0.7134, 0.5000), 'B4': (0.5073, 0.4927),
             'M1': (0.7424, 0.6331)}
rows_full = [('B1: majority class', 'B1'), ('B2: recipe popularity', 'B2'), ('B3: user mean rating', 'B3'),
             ('B4: content similarity', 'B4'), ('M1: logistic regression', 'M1'), ('M2: XGBoost', 'M2'),
             ('M3: neural network, Milestone 3', 'M3'), ('M3, improved', 'M3+'),
             ('XGBoost, improved features', 'XGB+'), ('XGBoost, improved + content risk', 'XGB+risk'),
             ('B6: Claude Code, one prompt', 'B6'), ('B6 without the test-row features', 'B6-'),
             (AVG_LABEL, 'AVG')]
lines = []
for label, k in rows_full:
    if k in TEAM_FULL:
        a, b = TEAM_FULL[k]
        lines.append('%s & %s & %s & --\\\\' % (label, fmt(a), fmt(b)))
    elif k in full:
        lines.append('%s & %s & %s & %s\\\\' % (label, fmt(full[k]['pooled']), fmt(full[k]['pu'].mean()),
                                               '' if k == 'M2' else ci(diff_vs_m2(full, k))))
    else:
        lines.append('%s & -- & -- & --\\\\' % label)
tab_full = ('\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nMethod & Pooled AUC & Per-user AUC & Per-user minus M2 [95\\% CI]\\\\\n'
            '\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
open(os.path.join(GEN, 'fb_main_full.tex'), 'w', encoding='utf-8').write(tab_full)

# M4 subset
TEAM_SUB = {'B2': (0.6220, 0.6233), 'B3': (0.7185, 0.5000), 'M1': (0.7471, 0.6465)}
m4_rows = {}
f = os.path.join(ROOT, 'results', 'exp_m4_reason.json')
R = json.load(open(f)) if os.path.exists(f) else None
GEM = {v: json.load(open(os.path.join(ROOT, 'results', 'exp_llm_rate_%s.json' % v)))
       for v in ('plain', 'numbers', 'claude_plain', 'claude_numbers')
       if os.path.exists(os.path.join(ROOT, 'results', 'exp_llm_rate_%s.json' % v))}


def ext(pooled, pu, d=None):
    return (pooled, pu, d)


m4_rows['M4'] = ext(0.706, 0.516)                         # notebook (numbers.tex)
m4_rows['M4n'] = ext(0.734, 0.623)                        # dev_m4_variants (A4)
if R:
    for key, name in [('M4r', 'direct'), ('M4re', 'explain')]:
        r = R['test'][name]
        m4_rows[key] = ext(r['ROC AUC'], r['per-user ROC AUC'])
for v, key in [('plain', 'B5'), ('numbers', 'B5n'), ('claude_plain', 'B5c'), ('claude_numbers', 'B5cn')]:
    if v in GEM:
        g = GEM[v]
        m4_rows[key] = ext(g['roc_auc']['llm'], g['per_user']['llm'], (g['per_user_llm_minus_xgb'], g['per_user_llm_minus_xgb_ci']))
rows_sub = [('B2: recipe popularity', 'B2'), ('B3: user mean rating', 'B3'), ('M1: logistic regression', 'M1'),
            ('M2: XGBoost', 'M2'), ('M3: neural network, Milestone 3', 'M3'), ('M3, improved', 'M3+'),
            ('XGBoost, improved + content risk', 'XGB+risk'), ('M4: nanochat', 'M4'),
            ('M4 + numbers in the prompt', 'M4n'), ('M4 + explanation training, answers at once', 'M4r'),
            ('M4 + explanation training, explains first', 'M4re'),
            ('B5: Gemini, M4 prompt', 'B5'), ('B5: Gemini, + numbers', 'B5n'), ('B5: Claude, M4 prompt', 'B5c'),
            ('B5: Claude, + numbers', 'B5cn'), ('B6: Claude Code, one prompt', 'B6'),
            ('B6 without the test-row features', 'B6-'), (AVG_LABEL, 'AVG')]
lines = []
for label, k in rows_sub:
    if k in TEAM_SUB:
        a, b = TEAM_SUB[k]
        lines.append('%s & %s & %s & --\\\\' % (label, fmt(a), fmt(b)))
    elif k in part:
        lines.append('%s & %s & %s & %s\\\\' % (label, fmt(part[k]['pooled']), fmt(part[k]['pu'].mean()),
                                               '' if k == 'M2' else ci(diff_vs_m2(part, k))))
    elif k in m4_rows:
        a, b, d = m4_rows[k]
        lines.append('%s & %s & %s & %s\\\\' % (label, fmt(a), fmt(b), '--' if d is None else ci((d[0], d[1]))))
    else:
        lines.append('%s & -- & -- & --\\\\' % label)
tab_sub = ('\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nMethod & Pooled AUC & Per-user AUC & Per-user minus M2 [95\\% CI]\\\\\n'
           '\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
open(os.path.join(GEN, 'fb_main_m4.tex'), 'w', encoding='utf-8').write(tab_sub)

# threshold metrics on the full test set: the team's saved comparison for B1-M2, the rewritten M3 cell for M3
from sklearn.metrics import average_precision_score
TEAM_THR = {  # t, accuracy, balanced accuracy, macro F1, disliked P, R, F1, AP
    'B1': (0.50, 0.9316, 0.5000, 0.4823, 0.0000, 0.0000, 0.0000, 0.0684),
    'B2': (0.87, 0.8829, 0.5254, 0.5262, 0.1191, 0.1112, 0.1150, 0.0995),
    'B3': (0.81, 0.8681, 0.5874, 0.5710, 0.1806, 0.2622, 0.2139, 0.1630),
    'B4': (0.06, 0.8592, 0.5068, 0.5056, 0.0785, 0.0985, 0.0874, 0.0731),
    'M1': (0.29, 0.8701, 0.6143, 0.5899, 0.2073, 0.3180, 0.2510, 0.1889),
    'M2': (0.85, 0.8742, 0.6092, 0.5894, 0.2093, 0.3022, 0.2474, 0.1860)}
lines = []
for label, k in rows_full[:6]:
    lines.append(label + ' & ' + ' & '.join('%.2f' % v if i == 0 else '%.3f' % v for i, v in enumerate(TEAM_THR[k])) + '\\\\')
for label, name, k in [('M3: neural network, Milestone 3', 'milestone3', 'M3'), ('M3, improved', best_m3, 'M3+')]:
    t = m3[name]['test']
    ap = average_precision_score(1 - y, 1 - preds[k]) if k in preds else float('nan')
    vals = [t['threshold'], t['accuracy'], t['balanced accuracy'], t['macro F1'], t['disliked precision'],
            t['disliked recall'], t['disliked F1'], ap]
    lines.append(label + ' & ' + ' & '.join('%.2f' % v if i == 0 else '%.3f' % v for i, v in enumerate(vals)) + '\\\\')
tab_thr = ('\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\nMethod & $t$ & Accuracy & BA & Macro F1 & Dislike P & Dislike R & '
           'Dislike F1 & Dislike AP\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
open(os.path.join(GEN, 'fb_thresh.tex'), 'w', encoding='utf-8').write(tab_thr)

# M3 variants, in the order they were run
DESC = {'milestone3': 'Milestone~3 model (early stopping, patience 3)',
        'longer': '60 epochs, no early stopping',
        'weight_decay': 'weight decay $10^{-4}$',
        'dropout': 'dropout 0.3, weight decay $10^{-5}$',
        'smaller': 'smaller: 16-number vectors, hidden layer 32',
        'wd_strong': 'strong weight decay, 0.05',
        'lr_low': 'learning rate $10^{-4}$',
        'pop_habits': '+ popularity and rating habits',
        'pop_habits_reg': '+ popularity and habits, dropout 0.3, weight decay $10^{-5}$',
        'pop_habits_wd': '+ popularity and habits, weight decay $10^{-4}$',
        'pop_habits_lr_low': '+ popularity and habits, learning rate $10^{-4}$',
        'pop_habits_strong': '+ popularity and habits, dropout 0.3, weight decay 0.05, learning rate $3\\times10^{-4}$'}
lines = []
for group in (False, True):
    for name in DESC:
        if name not in m3 or m3[name]['settings']['popularity'] != group:
            continue
        t = m3[name]['test']
        best_ep = max(m3[name]['curve'], key=lambda c: c['val_auc'])['epoch']
        lab = DESC[name] + (' \\textbf{(chosen)}' if name == best_m3 else '')
        lines.append('%s & %d & %d & %.3f & %.3f & %.3f & %.3f\\\\' % (lab, t['epochs run'], best_ep,
                     t['best validation ROC AUC'], t['ROC AUC'], t['per-user ROC AUC'], t['macro F1']))
    if not group:
        lines.append('\\midrule')
tab_m3 = ('\\begin{tabular}{@{}P{196pt}rrrrrr@{}}\n\\toprule\nVariant & Epochs & Best & Val.\\ AUC & Test AUC & Per-user & '
          'Macro F1\\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
open(os.path.join(GEN, 'fb_m3_variants.tex'), 'w', encoding='utf-8').write(tab_m3)

# macros for the text
mac = {}
def put(name, val):
    mac[name] = val
for k, tag in [('M3', 'MthreeOld'), ('M3+', 'MthreeNew'), ('XGB+', 'XgbPlus'), ('XGB+risk', 'XgbRisk'), ('B6', 'Claude'),
               ('M2', 'MtwoFull')]:
    if k in full:
        put(tag + 'AUC', '%.3f' % full[k]['pooled'])
        put(tag + 'User', '%.3f' % full[k]['pu'].mean())
        put(tag + 'SubAUC', '%.3f' % part[k]['pooled'])
        put(tag + 'SubUser', '%.3f' % part[k]['pu'].mean())
put('MthreeBestName', best_m3.replace('_', ' '))
for k, tag in [('B6', 'ClaudeVsBest'), ('B6-', 'ClaudeNoTVsBest')]:
    if k in full:
        d = boot_diff(full[k]['pu'], full['XGB+risk']['pu'])
        put(tag, '%+.3f [%+.3f, %+.3f]' % (d[0], d[1][0], d[1][1]))
if 'B6-' in full:
    put('ClaudeNoTAUC', '%.3f' % full['B6-']['pooled']); put('ClaudeNoTUser', '%.3f' % full['B6-']['pu'].mean())
if 'AVG' in full:      # our model averaged with B6 (no test-row features)
    put('AvgAUC', '%.3f' % full['AVG']['pooled']); put('AvgUser', '%.3f' % full['AVG']['pu'].mean())
    put('AvgSubUser', '%.3f' % part['AVG']['pu'].mean())
    for ref, tag in [('XGB+risk', 'AvgVsRisk'), ('B6-', 'AvgVsClaude')]:
        d = boot_diff(full['AVG']['pu'], full[ref]['pu'])
        put(tag, '%+.3f [%+.3f, %+.3f]' % (d[0], d[1][0], d[1][1]))
# B5 on M4's prompts: Gemini and Claude, plain and with numbers
for k, tag in [('B5', 'BfiveGem'), ('B5n', 'BfiveGemNum'), ('B5c', 'BfiveCl'), ('B5cn', 'BfiveClNum')]:
    if k in m4_rows:
        a, b, d = m4_rows[k]
        put(tag + 'AUC', '%.3f' % a); put(tag + 'User', '%.3f' % b)
        put(tag + 'VsMtwo', '%+.3f [%+.3f, %+.3f]' % (d[0], d[1][0], d[1][1]))
with open(os.path.join(GEN, 'fb_numbers.tex'), 'w', encoding='utf-8') as fh:
    for k, v in mac.items():
        fh.write('\\providecommand{\\%s}{}\\renewcommand{\\%s}{%s}\n' % (k, k, v))
print('wrote fb_main_full.tex, fb_main_m4.tex, fb_numbers.tex; best M3 variant:', best_m3)
