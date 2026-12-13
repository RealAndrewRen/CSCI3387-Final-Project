# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev test: (1) does the like model do better for users who give more low ratings ("picky" users), and does a
training set of only picky users help? (2) MovieLens-1M (about 40% of ratings below 4) through the same pipeline."""
import os, time, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from dev_env import load_env, WORK
import pref_data
from pref_lab import make_split, pair_features, fit_xgb, user_auc, run_experiment

t0 = time.time()
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S_fc = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
ar = pref_data.allrecipes()
S_ar = make_split(ar, 10, 11, 10, 60, max_users=10000)
ml = pref_data.movielens_1m(os.path.join(WORK, 'ml-1m'))
print('MovieLens ratings below 4: %.1f%%   Food.com: %.1f%%   Allrecipes: %.1f%%' % (
    100 * (ml['ratings']['rating'] < 4).mean(), 100 * (R['rating'] < 4).mean(), 100 * (ar['ratings']['rating'] < 4).mean()), flush=True)
S_ml = make_split(ml, 10, 11, 10, 60, max_users=3000)
print('splits ready %.0fs' % (time.time() - t0), flush=True)


def picky_table(S, name):
    T = S['targ']; u = T['u'].values; y = T['y'].values
    te, va = S['is_test'][u], S['is_val'][u]
    X = pair_features(S, u, T['item'].values, use_reviews=False)
    p_all = fit_xgb(X[~te], y[~te], va[~te]).predict_proba(X[te])[:, 1]
    ndis = S['u_ndis']                                    # dislikes among the first 10 ratings
    picky = ndis[u] >= 3
    trp = ~te & picky
    p_picky = fit_xgb(X[trp], y[trp], va[trp]).predict_proba(X[te])[:, 1]
    pop = X['pop_like_rate'].values[te]
    rows = []
    for g, mask in [('all test users', np.ones(te.sum(), bool)), ('0 dislikes in first 10', ndis[u][te] == 0),
                    ('1-2 dislikes', (ndis[u][te] >= 1) & (ndis[u][te] <= 2)), ('3+ dislikes (picky)', ndis[u][te] >= 3)]:
        uu, yy = u[te][mask], y[te][mask]
        row = {'dataset': name, 'test users': g, 'users': len(np.unique(uu)), 'targets below 4': 1 - yy.mean(),
               'pooled AUC': roc_auc_score(yy, p_all[mask]), 'per-user AUC': user_auc(uu, yy, p_all[mask]),
               'per-user AUC, popularity': user_auc(uu, yy, pop[mask])}
        if g.startswith('3+'):
            row['per-user AUC, trained on picky users only'] = user_auc(uu, yy, p_picky[mask])
            row['pooled AUC, trained on picky users only'] = roc_auc_score(yy, p_picky[mask])
        rows.append(row)
    return pd.DataFrame(rows)


pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
tabs = [picky_table(S, n) for S, n in [(S_fc, 'Food.com'), (S_ar, 'Allrecipes'), (S_ml, 'MovieLens-1M')]]
out = pd.concat(tabs, ignore_index=True)
print(out.round(3).to_string(), flush=True)
out.to_json('../results/exp_picky.json', orient='records', indent=1)
print('done %.0fs' % (time.time() - t0))
