# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Can our personalization features tell which recipes a user CHOSE to cook (their hidden later recipes) from
# popularity-matched recipes they never rated? Per-user AUC of single features, test users only.
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dev_env import load_env
ns = load_env()
test, pop = ns['test'], ns['pop_ratings']
rng = np.random.default_rng(0)
pos = test[['u', 'r']].copy()
pos['chosen'] = 1
# negatives: same number per user, drawn in proportion to how often recipes are rated (so popularity is matched)
neg_r = rng.choice(pop['r'].values, size=len(pos))
neg = pd.DataFrame({'u': pos['u'].values, 'r': neg_r, 'chosen': 0})
rated_by_user = set(zip(ns['user_ratings']['u'], ns['user_ratings']['r']))
neg = neg[[(a, b) not in rated_by_user for a, b in zip(neg['u'], neg['r'])]]
pairs = pd.concat([pos, neg], ignore_index=True)
pairs['y'] = 0
X = ns['make_features'](pairs, leave_one_out=False)
X['chosen'], X['u'] = pairs['chosen'].values, pairs['u'].values
res = {}
groups = [g for _, g in X.groupby('u')]
for c in [c for c in X.columns if c not in ('chosen', 'u')]:
    a = np.mean([roc_auc_score(g['chosen'], g[c]) if g[c].nunique() > 1 else 0.5 for g in groups])
    res[c] = max(a, 1 - a)
print('pairs: %d chosen, %d not chosen, %d users' % (len(pos), len(neg), len(groups)))
print(pd.Series(res).sort_values(ascending=False).round(3).head(10).to_string())
