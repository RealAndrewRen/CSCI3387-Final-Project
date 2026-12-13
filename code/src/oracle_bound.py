# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# How high could pooled ROC AUC go with perfect knowledge of each test user's dislike rate? (a leaky upper bound)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dev_env import load_env
import pref_lab
ns = load_env()
test = ns['test'].copy()
test['liked'] = (test['y'] == 1).astype(float)
g = test.groupby('u')['liked']
loo = (g.transform('sum') - test['liked']) / (g.transform('size') - 1)          # user's like rate on their OTHER hidden ratings
ok = loo.notna()
print('oracle 1 (user like rate on other hidden ratings): pooled AUC %.3f' % roc_auc_score(test['liked'][ok], loo[ok]))
xgb = ns['test_prob']
from scipy.stats import rankdata
for w in [0.5, 1.0, 2.0]:
    s = rankdata(loo[ok]) / ok.sum() * w + rankdata(xgb[ok.values]) / ok.sum()
    print('oracle 1 + XGBoost (weight %.1f): pooled AUC %.3f' % (w, roc_auc_score(test['liked'][ok], s)))
print('XGBoost alone on the same rows: %.3f' % roc_auc_score(test['liked'][ok], xgb[ok.values]))
