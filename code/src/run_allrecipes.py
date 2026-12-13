# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import json, pickle
import pref_lab
data = pickle.load(open('../results/allrecipes_data.pkl', 'rb'))
res = {}
def save(): json.dump(res, open('../results/pref_allrecipes.json', 'w'), indent=1, default=float)
res['k10'], S = pref_lab.run(data, 10, 11, 10, 60, label='Allrecipes k=10', diagnostics=True); save()
res['bpr'] = pref_lab.run_bpr(data, S, hybrid=False); save()
res['bpr_hybrid'] = pref_lab.run_bpr(data, S, hybrid=True); save()
del S
for k in [5, 10, 20]:
    res['history_k%d' % k], _ = pref_lab.run(data, k, 21, 20, 70, label='Allrecipes history k=%d (users >= 21)' % k); save()
