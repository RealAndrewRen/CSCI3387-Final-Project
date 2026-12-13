# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import json
from dev_env import load_env
import pref_lab, pref_data
ns = load_env()
data, rv = pref_data.foodcom(ns, with_reviews=True)
res = {}
def save(): json.dump(res, open('../results/pref_foodcom.json', 'w'), indent=1, default=float)
res['k10_reviews'], S = pref_lab.run(data, 10, 11, 10, 60, review_vec=rv, label='Food.com k=10 + reviews', diagnostics=True); save()
res['k10_noreviews'], _ = pref_lab.run(data, 10, 11, 10, 60, label='Food.com k=10, no reviews', use_reviews=False, S=S); save()
res['bpr'] = pref_lab.run_bpr(data, S, hybrid=False); save()
res['bpr_hybrid'] = pref_lab.run_bpr(data, S, hybrid=True); save()
del S
for k in [5, 10, 20]:
    res['history_k%d' % k], _ = pref_lab.run(data, k, 21, 20, 70, review_vec=rv, label='Food.com history k=%d (users >= 21)' % k); save()
