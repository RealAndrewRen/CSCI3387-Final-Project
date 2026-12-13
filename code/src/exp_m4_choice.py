# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (task A6): M4 retrained on the choice target ("would this user choose to cook this recipe?")
instead of liked versus disliked. Prompt = the user's last 10 ratings before the choice (with stars) + the candidate's
name and ingredients. Fine-tuning: 6,000 hidden choices of training users and 6,000 recipes they did not choose
(half drawn uniformly among recipes that existed that day, half by popularity). Test: 250 hidden choices of test users
(never seen by M4 or by the choice model), each against 99 recipes that existed that day, drawn uniformly (honest
test) or by popularity; the robust choice model and popularity are scored on exactly the same candidates."""
import json, os, time
# 8 GB laptop GPU: Windows lets CUDA spill into shared RAM instead of failing, so PyTorch never empties its cache and
# long scoring runs grow past the GPU (slow, then out of memory). Cap PyTorch at 90% and reclaim cached blocks early.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'garbage_collection_threshold:0.8')
import numpy as np, pandas as pd
from dev_env import load_env, cells_of
import pref_data
from pref_lab import make_split
import choice_lab as cl
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
assert 'loss.backward()' in code[6]
for src in code[:3]:
    exec(src, ns)
exec('from sklearn.metrics import roc_auc_score', ns)   # normally imported by the zero-shot cell, which is skipped
SMOKE = os.environ.get('SMOKE') == '1'                  # quick end-to-end check on the CPU with tiny sizes
N_FIT, N_VAL, N_TEST, N_NEG = (16, 32, 6, 9) if SMOKE else (6000, 500, 250, 99)
if SMOKE:
    ns['eval_every'] = 1

# the choice split and context (as in the notebook's choice section)
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'submitted']).set_index('id')
sub_day = cl.to_day(raw.loc[ns['recipes']['id'], 'submitted'].values)
C = cl.build_context(data, S, pool_plus, authors=ns['contributor'], available_day=sub_day)
E, T = C['E'], cl.targets(C)
ex_users = np.sort(S['hist']['user'].unique())
m2_test_users = set(ns['test']['user_id'].unique())
uid = ex_users[T['u'].values]
same_test = np.mean([x in m2_test_users for x in ex_users[S['is_test']]])
log('choice-split test users that are also Milestone 2 test users: %.1f%%' % (100 * same_test))
is_test = S['is_test'][T['u'].values] & np.array([x in m2_test_users for x in uid])
is_val = S['is_val'][T['u'].values] & ~np.array([x in m2_test_users for x in uid])
is_fit = ~S['is_test'][T['u'].values] & ~S['is_val'][T['u'].values] & ~np.array([x in m2_test_users for x in uid])

# prompts: one "moment" = (user, rank); its history = the user's last 10 ratings before that rank
moments = {}
def moment(u, k):
    key = (int(u), int(k))
    if key not in moments:
        f = C['first_row'][u]
        h = E.iloc[f + max(0, k - 10):f + k]
        moments[key] = (len(moments), '\n'.join('- %s: %d stars' % (ns['recipe_name'][r], s) for r, s in zip(h['item'], h['rating'])))
    return moments[key][0]
ns['moment_text'] = moment_text = {}
exec('''
def make_prompt(mid, r):
    q = ('A Food.com user recently cooked and rated these recipes (oldest first):\\n' + moment_text[mid] +
         '\\n\\nCandidate recipe: ' + recipe_name[r] + '\\nIngredients: ' + recipe_ingr_text[r] +
         '\\n\\nWould this user choose to cook this recipe next? Answer Yes or No.')
    return tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True)
''', ns)

def rows(u, k, r, y):
    mids = [moment(a, b) for a, b in zip(u, k)]
    return pd.DataFrame({'u': mids, 'r': r, 'y': y})

def examples(mask, n_pos, seed):
    rng = np.random.default_rng(seed)
    P = T[mask].sample(n_pos, random_state=seed)
    out = [rows(P['u'].values, P['rank'].values, P['item'].values, 1)]
    half = len(P) // 2
    for how, part in [('uniform', P.iloc[:half]), ('popular', P.iloc[half:])]:
        nu, nr, nd, keep = cl.sample_negatives_at(C, part['u'].values, part['day'].values, 1, rng, how)
        out.append(rows(nu, part['rank'].values[keep], nr, -1))
    return pd.concat(out, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

ns['ft_train'] = examples(is_fit, N_FIT, 0)
ns['ft_val'] = examples(is_val, N_VAL, 1)
pos = T[is_test].sample(N_TEST, random_state=2).reset_index(drop=True)
rng = np.random.default_rng(2)
test_sets = {}
for proto, how in [('honest (existed that day, uniform)', 'uniform'), ('popularity-matched', 'popular')]:
    nu, nr, nd, keep = cl.sample_negatives_at(C, pos['u'].values, pos['day'].values, N_NEG, rng, how)
    test_sets[proto] = {'grp': np.repeat(np.arange(len(pos)), N_NEG)[keep], 'u': nu, 'k': np.repeat(pos['rank'].values, N_NEG)[keep],
                        'd': nd, 'r': nr}
pos_rows = rows(pos['u'].values, pos['rank'].values, pos['item'].values, 1)
neg_rows = {p: rows(s['u'], s['k'], s['r'], -1) for p, s in test_sets.items()}
moment_text.update({mid: text for mid, text in moments.values()})
log('%d fine-tuning, %d validation, %d test prompts; %d moments' % (
    len(ns['ft_train']), len(ns['ft_val']), len(pos_rows) + sum(len(v) for v in neg_rows.values()), len(moments)))
print(ns['make_prompt'](pos_rows['u'][0], pos_rows['r'][0]), flush=True)

# the robust choice model and popularity on the same candidates (CPU, before the GPU part)
TR = cl.training_rows(C, 3, 3, 2)
honest = [c for c in TR['X'].columns if c not in cl.LATER_DATA]
robust = cl.fit_choice(TR, honest, ('uniform', 'popular', 'any'))
del TR
Xp = cl.choice_features(C, pos['u'].values, pos['rank'].values, pos['day'].values, pos['item'].values)
Xn = {p: cl.choice_features(C, s['u'], s['k'], s['d'], s['r']) for p, s in test_sets.items()}
log('robust choice model fit (%d trees) and scored' % (robust.best_iteration + 1))

# M4 on the choice target: load, fine-tune (same loop as the notebook), score
import torch
if torch.cuda.is_available():                   # the 90% cap (see the top of this file)
    torch.cuda.set_per_process_memory_fraction(0.9)
for i in (4, 6):
    t = time.time(); exec(code[i], ns); log('m4 cell %d done (%.0fs)' % (i, time.time() - t))
    if i == 4:      # GPU memory (8 GB laptop): scoring needs no key/value cache (only used to generate text); same scores
        ns['lm'].config.use_cache = False
import gc, torch                                # free training-only memory before scoring
for k in ('optimizer', 'scheduler', 'best_state', 'loss'):
    ns.pop(k, None)
gc.collect(); torch.cuda.empty_cache()
t = time.time()
m4_pos = ns['lm_predict'](pos_rows)
m4_neg = {p: ns['lm_predict'](v) for p, v in neg_rows.items()}
log('scored the test prompts (%.0fs)' % (time.time() - t))

def within_rank(sp, grp, sn):
    s = pd.Series(np.r_[sp, sn]); g = np.r_[np.arange(len(sp)), grp]
    r = s.groupby(g).rank(pct=True).values
    return r[:len(sp)], r[len(sp):]
uniq, inv = np.unique(pos['u'].values, return_inverse=True)
rb = np.random.default_rng(0); boots = [rb.integers(0, len(uniq), len(uniq)) for _ in range(20 if SMOKE else 500)]
res = []
for p, s in test_sets.items():
    grp = s['grp']
    scores = {'popularity so far': (Xp['t_pop_past_log'].values, Xn[p]['t_pop_past_log'].values),
              'robust choice model': (cl.model_scorer(robust)(Xp), cl.model_scorer(robust)(Xn[p])),
              'M4 trained on the choice target': (m4_pos, m4_neg[p])}
    a, b = within_rank(*scores['robust choice model'][:1], grp, scores['robust choice model'][1])
    c, d = within_rank(m4_pos, grp, m4_neg[p])
    scores['rank average: robust + M4'] = (0.5 * a + 0.5 * c, 0.5 * b + 0.5 * d)
    for name, (sp, sn) in scores.items():
        h = cl.hits(sp, grp, sn)[0]
        per = np.bincount(inv, weights=h); cnt = np.bincount(inv)
        lo, hi = np.percentile([per[x].sum() / cnt[x].sum() for x in boots], [2.5, 97.5])
        res.append({'test': p, 'model': name, 'HR@10': h.mean(), 'low': lo, 'high': hi})
out = pd.DataFrame(res)
pd.set_option('display.width', 200)
print(out.pivot(index='model', columns='test', values='HR@10').round(3).to_string(), flush=True)
print(out.round(3).to_string(), flush=True)
json.dump({'results': out.to_dict('records'), 'curve': ns['curve'], 'n_test_choices': len(pos), 'same_test_users': same_test,
           'minutes': (time.time() - T0) / 60},
          open('../results/exp_m4_choice%s.json' % ('_smoke' if SMOKE else ''), 'w'), indent=1, default=float)
log('done')
