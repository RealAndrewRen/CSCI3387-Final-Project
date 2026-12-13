# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev experiment (task A2): does M4 close the gap to XGBoost when the prompt also states XGBoost's three strongest
# signals: the user's mean rating, how many of their history ratings are 1-3 stars, and the recipe's popularity
# and like rate among other users? Same fine-tuning examples, seeds and test users as the notebook's M4; only
# make_prompt changes. The numbers are exactly the Milestone 2 feature values XGBoost uses for that row.
import json, time
import numpy as np
from dev_env import load_env, cells_of
T0 = time.time()
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
assert 'loss.backward()' in code[6] and 'boot = []' in code[9]
for src in code[:3]:
    exec(src, ns)

feat = {}
for X, T in [(ns['X_train_df'], ns['train']), (ns['X_test_df'], ns['test'])]:
    for key in zip(T['u'].values, T['r'].values, X['u_mean_rating'].values, X['u_n_disliked'].values,
                   X['pop_like_rate'].values, X['pop_log_count'].values):
        feat[key[:2]] = key[2:]
ns['prompt_feat'] = feat
exec('''
def make_prompt(u, r):
    mean, n_dis, like_rate, log_count = prompt_feat[(u, r)]
    question = ('A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\\n' + history_text[u] +
                '\\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (mean, n_dis) +
                '\\n\\nNew recipe: ' + recipe_name[r] + '\\nIngredients: ' + recipe_ingr_text[r] +
                '\\nOther users rated this recipe %d times, and about %d%% of them gave it 4 or 5 stars.'
                % (round(np.expm1(log_count)), round(100 * like_rate)) +
                '\\n\\nWill this user rate the new recipe 4 or 5 stars? Answer Yes or No.')
    return tok.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True)
''', ns)
print(ns['make_prompt'](ns['test']['u'].iloc[0], ns['test']['r'].iloc[0]), flush=True)
for i, src in enumerate(code[3:10], start=3):
    t = time.time()
    exec(src, ns)
    print('=== m4 cell %d done (%.0fs)' % (i, time.time() - t), flush=True)
tab = ns['m4_table']
print(tab.to_string(), flush=True)
boot = ns['boot']
iv = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]
out = {'table': tab.reset_index().to_dict('records'), 'curve': ns['curve'],
       'ci': {'xgb': iv(boot[:, 0]), 'm4_numbers': iv(boot[:, 1]), 'blend': iv(boot[:, 2]),
              'm4_numbers_minus_xgb': iv(boot[:, 1] - boot[:, 0]), 'blend_minus_xgb': iv(boot[:, 2] - boot[:, 0])},
       'w_blend': float(ns['w_blend']), 'minutes': (time.time() - T0) / 60}
json.dump(out, open('../results/exp_prompt.json', 'w'), indent=1, default=float)
print('done in %.0f min' % out['minutes'], flush=True)
