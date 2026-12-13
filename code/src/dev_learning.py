# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev only: does the app learn the right weights from ratings? Two simulated groups of people rate the app's top 6
# picks for varied requests (random favorites, pantries and budgets): one rates up the picks that use more of their
# pantry, the other the cheaper picks. Uses only the saved bundle (seconds to load). Not part of the notebook.
import os, sys, shutil, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import recipe_app as ra

B = ra.load_bundle(os.path.join(ROOT, 'recipe_app_bundle'))
popular = [B['recipe_name'][r] for r in np.argsort(-B['S']['pop_count'], kind='stable')[:300]]
kitchen = B['kitchen_choices'][:80]
checks = {}
for group, rule in [('pantry users', lambda P: P['pantry'] >= P['pantry'].median()),
                    ('thrifty', lambda P: P['cost'] <= P['cost'].median())]:
  folder = os.path.join(ROOT, 'results', 'dev_work', 'learn_' + group.replace(' ', '_'))
  shutil.rmtree(folder, ignore_errors=True); os.makedirs(folder)
  ra.attach(B, folder)
  rng = np.random.default_rng(1)
  history = []
  t = time.time()
  for i in range(80):
    likes = list(rng.choice(popular, 2, replace=False))
    pantry = {k: None for k in rng.choice(kitchen, rng.integers(5, 9), replace=False)}
    res = ra.recommend(B, likes, [], pantry, budget=float(rng.integers(5, 16)))
    if not res['feasible']:
      continue
    P = res['parts'].iloc[:6]
    up = rule(P).values
    ra.record_ratings(B, [{'item': int(r), 'liked': int(up[j]), 'source': 'sim', 'shown_rank': j + 1,
                           **{p: float(P[p].iloc[j]) for p in ra.PARTS}} for j, r in enumerate(res['recipes'][:6])])
    if (i + 1) % 20 == 0:
      history.append({'requests': i + 1, 'ratings': B['n_learned'], **{k: round(v, 2) for k, v in B['weights'].items()}})
  print('%s (%.0fs):\n%s' % (group, time.time() - t, pd.DataFrame(history).to_string(index=False)), flush=True)
  w = B['weights']
  if group == 'pantry users':
    checks['pantry users: pantry weight up'] = w['pantry'] > ra.DEFAULT_WEIGHTS['pantry']
  else:
    checks['thrifty: cost weight up'] = w['cost'] > ra.DEFAULT_WEIGHTS['cost']
  checks[group + ': expiring (never varied) kept its default'] = w['expiring'] == ra.DEFAULT_WEIGHTS['expiring']
for k, v in checks.items():
  print('%-50s %s' % (k, 'OK' if v else 'FAILED'))
print('all checks passed' if all(checks.values()) else 'SOME CHECKS FAILED')
