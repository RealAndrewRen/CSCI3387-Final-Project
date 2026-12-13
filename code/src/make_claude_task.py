# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Data folder for the single-prompt Claude baseline (Milestone 3 feedback): the shared split as plain CSV files, test
ratings withheld. Written to ../../claude_single_prompt/ (outside the project, so the agent sees no project code);
the test labels go to results/dev_work/claude_single_prompt_test_labels.csv for scoring.
usage: python make_claude_task.py"""
import os
import numpy as np, pandas as pd
from dev_env import load_env, ROOT

OUT = os.path.abspath(os.path.join(ROOT, '..', 'claude_single_prompt'))
os.makedirs(OUT, exist_ok=True)
ns = load_env()
rec_ids = ns['recipes']['id'].values
uid = lambda T: T['user_id'].values


def ratings(T, with_stars=True):
    d = pd.DataFrame({'user_id': uid(T), 'recipe_id': T['recipe_id'].values, 'date': T['date'].values})
    if with_stars:
        d['stars'] = T['rating'].values
    return d


raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'))
raw[raw['id'].isin(rec_ids)].to_csv(os.path.join(OUT, 'recipes.csv'), index=False)
ratings(ns['history']).to_csv(os.path.join(OUT, 'histories.csv'), index=False)
tr = ratings(ns['train'])
tr.to_csv(os.path.join(OUT, 'train.csv'), index=False)
pool = ns['pop_ratings'].drop(index=ns['train'].index, errors='ignore')
pool_out = ratings(pool)       # other ratings by non-test users (no test user's ratings are in the pool)
pool_out.to_csv(os.path.join(OUT, 'other_ratings.csv'), index=False)
te = ratings(ns['test'], with_stars=False)
te.insert(0, 'row_id', np.arange(len(te)))
te.to_csv(os.path.join(OUT, 'test.csv'), index=False)
lab = pd.DataFrame({'row_id': te['row_id'], 'user_id': te['user_id'], 'liked': (ns['test']['y'].values == 1).astype(int),
                    'stars': ns['test']['rating'].values})
lab.to_csv(os.path.join(ROOT, 'results', 'dev_work', 'claude_single_prompt_test_labels.csv'), index=False)
for f in sorted(os.listdir(OUT)):
    print('%-20s %8.1f MB' % (f, os.path.getsize(os.path.join(OUT, f)) / 1e6))
print('train users %d, rows %d; test users %d, rows %d; history users %d; other ratings %d' % (
    tr['user_id'].nunique(), len(tr), te['user_id'].nunique(), len(te), ns['history']['user_id'].nunique(), len(pool_out)))
print(OUT)
