# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Four more ideas on Food.com (history = first 10 ratings, no review features for speed)
import json, numpy as np, pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from dev_env import load_env
import pref_lab, pref_data
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
S = pref_lab.make_split(data, 10, 11, 10, 60)
res = {}
keys = ['cook_hr10_uniform', 'cook_hr10_popular', 'liked_hr10_cook_x_like', 'like_per_user_auc', 'like_per_user_auc_popularity']
def show(name, out):
    res[name] = {k: out[k] for k in keys}
    print('%-34s' % name, '  '.join('%s %.3f' % (k.replace('_uniform', '').replace('like_per_user_auc', 'pu_auc'), out[k]) for k in keys), flush=True)
    json.dump(res, open('../results/exp_more.json', 'w'), indent=1)

out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, S=S, use_reviews=False, verbose=False); show('baseline', out)

# 1) hybrid BPR trained WITHOUT target ratings, its score fed to XGBoost
_, bpr_score = pref_lab.run_bpr(data, S, hybrid=True, train_targets=False, return_scorer=True, verbose=False)
f_bpr = lambda S_, u, r: {'bpr_hybrid_score': bpr_score(np.asarray(u), np.asarray(r))}
out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, S=S, use_reviews=False, verbose=False, extra_fn=f_bpr); show('+ hybrid BPR score', out)

# 2) recency inside the history (last 3 liked recipes) and seasonality
h = S['hist'].sort_values(['u', 'rank'])
last3 = h[h['y'] == 1].groupby('u').tail(3)
H3 = sparse.csr_matrix((np.ones(len(last3)), (last3['u'], last3['item'])), shape=(S['n_u'], S['n_items']))
p3_ing, p3_tag = normalize(H3 @ S['ingr_t']).tocsr(), normalize(H3 @ S['tags_t']).tocsr()
R = data['ratings']; pool = R[~R['user'].isin(set(h['user']))]
month = pd.to_datetime(pool['date']).dt.month.values - 1
M = np.zeros((S['n_items'], 12)); np.add.at(M, (pool['item'].values, month), 1)
season = (M + 1) / (M.sum(1, keepdims=True) + 12) * 12          # >1 = more popular than usual in that month
end_month = pd.to_datetime(h.groupby('u')['date'].max()).dt.month.reindex(range(S['n_u'])).values - 1
def f_recent(S_, u, r):
    u, r = np.asarray(u), np.asarray(r)
    return {'sim_ing_last3': pref_lab.row_dot(p3_ing, S_['ingr_t'], u, r),
            'sim_tag_last3': pref_lab.row_dot(p3_tag, S_['tags_t'], u, r),
            'season_ratio': season[r, end_month[u]]}
out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, S=S, use_reviews=False, verbose=False, extra_fn=f_recent); show('+ recent history + season', out)

# 3) everything together
f_all = lambda S_, u, r: {**f_bpr(S_, u, r), **f_recent(S_, u, r)}
out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, S=S, use_reviews=False, verbose=False, extra_fn=f_all); show('+ all of the above', out)

# 4) stricter label: 5 stars vs 4 or fewer (new split, same users)
out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, use_reviews=False, verbose=False, like_threshold=5); show('label = 5 stars vs <= 4', out)
