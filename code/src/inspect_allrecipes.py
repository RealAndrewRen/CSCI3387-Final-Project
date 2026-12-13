# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import os, sys
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
p = os.path.expanduser(r'~\.cache\kagglehub\datasets\elisaxxygao\foodrecsysv1\versions\1')
parts = []
for f in ['core-data-train_rating.csv', 'core-data-valid_rating.csv', 'core-data-test_rating.csv']:
    d = pd.read_csv(os.path.join(p, f))
    print(f, d.shape, d.columns.tolist())
    print(d.head(3).to_string())
    parts.append(d)
tr = pd.concat(parts)
u, r, s = tr.columns[:3]
print('users', tr[u].nunique(), 'recipes', tr[r].nunique(), 'ratings', len(tr))
print(tr[s].value_counts().sort_index())
c = tr.groupby(u).size()
print('ratings per user: median', c.median(), 'p10', c.quantile(.1), '>=21:', (c >= 21).sum())
ci = tr.groupby(r).size()
print('ratings per recipe: median', ci.median(), 'mean', round(ci.mean(), 1))
rec = pd.read_csv(os.path.join(p, 'core-data_recipe.csv'), nrows=3)
print(rec.columns.tolist())
for col in rec.columns:
    print('--', col, ':', str(rec[col].iloc[0])[:400])
