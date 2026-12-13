# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Export M4's exact examples as plain question text, so larger open models can be fine-tuned on the same data
(exp_bigllm.py). Same fitting/validation users, seeds and 600 test users as the notebook's M4.
Splits: train12k (the notebook's 12,000 balanced examples), trainall (every balanced example, as in task A1),
val (the notebook's 3,000 validation examples, natural mix), test (M4's 12,218 test rows).
Each row has the plain prompt and the prompt with the four numbers (task A4), plus the saved test-row predictions
of M2, the best model (XGBoost + content risk) and B6 without test-row features, for paired comparisons.
Writes results/dev_work/bigllm/data.parquet.
usage: python exp_bigllm_export.py"""
import os
import numpy as np, pandas as pd
from dev_env import load_env, cells_of, ROOT

OUT = os.path.join(ROOT, 'results', 'dev_work', 'bigllm')
os.makedirs(OUT, exist_ok=True)
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for src in code[:3]:          # device, settings, recipe text + history text (+ nanochat tokenizer, unused here)
    exec(src, ns)
assert ns['n_ft_train'] == 12000 and ns['n_m4_test_users'] == 600, 'run on the GPU machine (cell 1 shrinks sizes on CPU)'

feat = {}
for X, T in [(ns['X_train_df'], ns['train']), (ns['X_test_df'], ns['test'])]:
    for key in zip(T['u'].values, T['r'].values, X['u_mean_rating'].values, X['u_n_disliked'].values,
                   X['pop_like_rate'].values, X['pop_log_count'].values):
        feat[key[:2]] = key[2:]


def question(u, r, numbers):
    """the notebook's M4 question (task A4 adds the four numbers), without any chat template"""
    q = 'A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + ns['history_text'][u]
    if numbers:
        mean, n_dis, like_rate, log_count = feat[(u, r)]
        q += '\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (mean, n_dis)
    q += '\n\nNew recipe: ' + ns['recipe_name'][r] + '\nIngredients: ' + ns['recipe_ingr_text'][r]
    if numbers:
        q += '\nOther users rated this recipe %d times, and about %d%% of them gave it 4 or 5 stars.' % (
            round(np.expm1(log_count)), round(100 * like_rate))
    return q + '\n\nWill this user rate the new recipe 4 or 5 stars? Answer Yes or No.'


def frame(rows, split):
    return pd.DataFrame({'split': split, 'u': rows['u'].values, 'r': rows['r'].values,
                         'y': (rows['y'].values == 1).astype(np.int8),
                         'q_plain': [question(u, r, False) for u, r in zip(rows['u'].values, rows['r'].values)],
                         'q_num': [question(u, r, True) for u, r in zip(rows['u'].values, rows['r'].values)]})


exec(code[3], ns)                                   # the notebook's 12,000 + 3,000
parts = [frame(ns['ft_train'], 'train12k'), frame(ns['ft_val'], 'val')]
parts[1]['p_m2'] = ns['val_prob'][ns['val_pick']]
ns['n_ft_train'] = 10 ** 9                          # task A1: every balanced example (its own sample)
exec(code[3], ns)
parts.append(frame(ns['ft_train'], 'trainall'))

test = ns['test']
m4_users = np.random.default_rng(ns['lm_seed']).choice(np.unique(test['u']), ns['n_m4_test_users'], replace=False)
mask = np.isin(test['u'].values, m4_users)
t = frame(test[mask], 'test')
t['test_row'] = np.flatnonzero(mask)
t['p_m2'] = ns['test_prob'][mask]
risk = np.load(os.path.join(ROOT, 'results', 'dev_work', 'risk_test_preds.npy'))   # rows: base, base_risk, ...
t['p_best'] = risk[1][mask]
c = pd.read_csv(os.path.join(ROOT, '..', 'claude_single_prompt', 'predictions_no_target_rows.csv'))
p = pd.Series(c[[k for k in c.columns if k != 'row_id'][0]].values, index=c['row_id'].values).reindex(np.arange(len(test)))
t['p_b6m'] = p.fillna(p.median()).values[mask]
parts.append(t)

df = pd.concat(parts, ignore_index=True)
df['test_row'] = df['test_row'].fillna(-1).astype(int)
df.to_parquet(os.path.join(OUT, 'data.parquet'), index=False)
print(df.groupby('split').agg(n=('y', 'size'), liked=('y', 'mean'), users=('u', 'nunique')))
print(df[df.split == 'test'].iloc[0]['q_num'])
