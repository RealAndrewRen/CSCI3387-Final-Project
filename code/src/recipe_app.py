# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""What should I cook? The recipe app. Run: python recipe_app_bundle/recipe_app.py"""
import os, sys, re, json, time, shutil, itertools, html as html_lib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
import joblib

BUNDLE_FILE, FEEDBACK_FILE = 'bundle.joblib', 'feedback.csv'
PARTS = ['preference', 'pantry', 'expiring', 'cost', 'others', 'dish']
SIGNS = np.array([1, 1, 1, -1, 1, 1])        # cost counts against a recipe
# weights learned on Reddit "what can I make with ..." requests (validation posts; see the notebook); 'others' is zero
# until app users rate recipes, so its weight could not be learned there and stays as it was
DEFAULT_WEIGHTS = {'preference': 0.5, 'pantry': 2.0, 'expiring': 1.0, 'cost': 0.25, 'others': 0.5, 'dish': 1.0}
PRIOR_RATINGS = 50
MIN_RATINGS = 10
FEEDBACK_COLS = ['time', 'item', 'recipe_id', 'recipe', 'liked', 'source', 'shown_rank'] + PARTS + ['likes', 'dislikes']
NO_LIMIT = {'minutes': 240, 'calories': 2000}
RELAX_STEP = {'budget': 5.0, 'max_minutes': 30.0, 'min_protein_g': 20.0, 'max_calories': 200.0, 'min_servings': 2.0}
N_SHOWN = 6
PREF_TASTE_WEIGHT, PREF_POPULARITY_SHARE = 0.05, 0.1  # chosen on validation users
SHOW_N = {'Show top 6': 6, 'Show top 30': 30, 'Show all': None}
SHOW_CHOICES = list(SHOW_N)
EXAMPLES = [
  (['chicken enchiladas', 'beef tacos', 'mexican rice'], ['tuna casserole'],
   ['chicken breast', 'onion', 'tortilla', 'cheddar', 'garlic'], ['tomato', 'sour cream'], 8, 45, 4, 0, None, []),
  (['banana bread', 'chocolate chip cookies', 'blueberry muffins'], [],
   ['flour', 'sugar', 'butter', 'egg', 'milk', 'walnut'], ['banana'], 5, None, 6, 0, None, ['vegetarian'])]


EXAMPLE_LABELS = ['Tex-Mex fan, 4 people, $8', 'Vegetarian baker, $5']


def example_label(ex):
  """a short name for an example that is not in EXAMPLES, shown on its button in the app"""
  likes, budget, diet = ex[0], ex[4], ex[9]
  return 'Likes %s, $%d%s' % (likes[0], budget, ''.join(', ' + d for d in diet))


# the bundle
def make_bundle(S, C, time_today, choice_model, like_model, taster, taster_vec, taster_thr, recipe_name, recipe_ids,
                minutes, calories, protein_g, servings, photo, category, ingredients_01, col_name, col_price, is_staple,
                banned_by_diet, ingr_dict=None, display_name=None, dropped=None):
  """Collect what the app needs from the notebook."""
  keep = ['n_items', 'pop_count', 'pop_liked', 'pop_rated', 'prior', 'item_first_day', 'pool_key', 'pool_day0', 'num',
          'ingr_t', 'tags_t', 'Lc', 'Ac']
  vec = taster_vec.__class__.__new__(taster_vec.__class__)
  vec.__dict__.update({k: v for k, v in taster_vec.__dict__.items() if k != 'stop_words_'})
  B = {'S': {k: S[k] for k in keep if k in S},
       'auth': C['auth'], 'n_auth': C['n_auth'],
       'time_today': time_today.astype(np.float32).reset_index(drop=True),
       'choice_model': choice_model, 'like_model': like_model,
       'taster': taster, 'taster_vec': vec, 'taster_thr': float(taster_thr),
       'recipe_name': np.asarray(recipe_name), 'recipe_ids': np.asarray(recipe_ids),
       'minutes': np.asarray(minutes), 'calories': np.asarray(calories), 'protein_g': np.asarray(protein_g),
       'servings': np.asarray(servings, dtype=float), 'photo': np.asarray(photo), 'category': np.asarray(category),
       'ingredients_01': sparse.csr_matrix(ingredients_01), 'col_name': np.asarray(col_name),
       'col_price': np.asarray(col_price, dtype=float), 'is_staple': np.asarray(is_staple, bool),
       'banned_by_diet': {d: np.asarray(v, bool) for d, v in banned_by_diet.items()},
       'match_cache': {}, 'created': time.strftime('%Y-%m-%d %H:%M')}
  B['nutrition_ok'] = nutrition_ok(B['calories'], B['protein_g'])
  add_text_data(B, ingr_dict, display_name, dropped)
  uses = np.asarray(B['ingredients_01'].sum(axis=0)).ravel()
  names = dict.fromkeys(B['col_name'][j] for j in np.argsort(-uses, kind='stable')[:1000])
  B['kitchen_choices'] = [n for n in names if len(pantry_matches(B, n)) > 0]
  _start_learning(B, None)
  return B


def add_text_data(B, ingr_dict=None, display_name=None, dropped=None):
  """Add the ingredient dictionary, readable names and dropped original strings."""
  if ingr_dict is not None:
    B['ingr_dict'] = {' '.join(str(k).lower().split()): int(v) for k, v in ingr_dict.items()}
  if display_name is not None:
    B['display_name'] = np.asarray(display_name, dtype=object)
  if dropped is not None:
    B['extra_01'], B['extra_names'], B['extra_price'] = sparse.csr_matrix(dropped[0]), np.asarray(dropped[1]), np.asarray(dropped[2], float)
  B['match_cache'], B['extra_cache'] = {}, {}


def save_bundle(B, folder):
  """Write the bundle, a copy of this file and a short README to folder."""
  os.makedirs(folder, exist_ok=True)
  joblib.dump({k: v for k, v in B.items() if not k.startswith('_') and k not in ('feedback', 'feedback_path', 'community', 'weights',
                                                                               'n_learned', 'match_cache', 'extra_cache')},
              os.path.join(folder, BUNDLE_FILE), compress=3)
  here = os.path.abspath(__file__) if '__file__' in globals() else None
  if here and os.path.exists(here) and os.path.dirname(here) != os.path.abspath(folder):
    shutil.copy(here, os.path.join(folder, 'recipe_app.py'))
  with open(os.path.join(folder, 'README.txt'), 'w', encoding='utf-8') as f:
    f.write('The recipe app with its trained models (saved %s).\n\n'
            'Start it:   python recipe_app.py          (from this folder; opens a browser tab)\n'
            'Notebook:   import sys; sys.path.insert(0, "<this folder>"); import recipe_app; recipe_app.launch("<this folder>")\n\n'
            'Needs numpy, pandas, scipy, scikit-learn, xgboost, joblib and gradio.\n'
            'Ratings given in the app are saved in feedback.csv here; delete that file to start learning from scratch.\n'
            % B['created'])
  return sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder)) / 1e6


def load_bundle(folder):
  B = joblib.load(os.path.join(folder, BUNDLE_FILE))
  B['match_cache'], B['extra_cache'] = {}, {}
  B.setdefault('nutrition_ok', nutrition_ok(B['calories'], B['protein_g']))
  attach(B, folder)
  return B


# learning
def attach(B, folder):
  """Learn from the ratings saved in folder/feedback.csv, and save new ratings there."""
  _start_learning(B, folder)


def _start_learning(B, folder):
  path = os.path.join(folder, FEEDBACK_FILE) if folder else None
  B['feedback_path'] = path
  B['feedback'] = pd.read_csv(path) if path and os.path.exists(path) else pd.DataFrame(columns=FEEDBACK_COLS)
  _relearn(B)


def _relearn(B):
  """Recompute what other app users think of each recipe, and refit the weights of the score's parts."""
  fb = B['feedback']
  n = B['S']['n_items']
  up = np.bincount(fb['item'].astype(int), weights=fb['liked'].astype(float), minlength=n) if len(fb) else np.zeros(n)
  total = np.bincount(fb['item'].astype(int), minlength=n).astype(float) if len(fb) else np.zeros(n)
  B['community'] = (2 * up - total) / (total + 5)
  B['weights'], B['n_learned'] = learn_weights(fb)


def learn_weights(feedback):
  """Logistic regression of 'rated up' on the parts of the score."""
  w0 = np.array([DEFAULT_WEIGHTS[p] for p in PARTS])
  if len(feedback) and 'dish' not in feedback:                      # ratings saved before the dish part existed
    feedback = feedback.assign(dish=0.0)
  d = feedback.dropna(subset=PARTS) if len(feedback) else feedback
  if len(d) < MIN_RATINGS or d['liked'].astype(int).nunique() < 2:
    return dict(DEFAULT_WEIGHTS), len(d)
  from sklearn.linear_model import LogisticRegression
  X = d[PARTS].values.astype(float) * SIGNS
  varies = X.std(axis=0) > 1e-6
  w = w0.copy()
  if varies.any():
    beta = np.clip(LogisticRegression(C=1.0).fit(X[:, varies], d['liked'].astype(int).values).coef_.ravel(), 0, None)
    if beta.sum() > 0:
      a = len(d) / (len(d) + PRIOR_RATINGS)
      w[varies] = (1 - a) * w0[varies] + a * beta * w0[varies].sum() / beta.sum()
  return dict(zip(PARTS, w)), len(d)


def record_ratings(B, rows):
  """rows: dicts with item, liked (1/0), source, shown_rank, the parts of the score, likes, dislikes."""
  if not rows:
    return
  df = pd.DataFrame([{**{c: np.nan for c in FEEDBACK_COLS}, **r} for r in rows])[FEEDBACK_COLS]
  df['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
  df['recipe_id'] = B['recipe_ids'][df['item'].astype(int)]
  df['recipe'] = B['recipe_name'][df['item'].astype(int)]
  if B.get('feedback_path'):
    df.to_csv(B['feedback_path'], mode='a', header=not os.path.exists(B['feedback_path']), index=False)
  B['feedback'] = df if not len(B['feedback']) else pd.concat([B['feedback'], df], ignore_index=True)
  _relearn(B)


def learning_status(B):
  w = B['weights']
  return ('The app has learned from **%d** rating%s so far. Score weights now: preference %.2f, kitchen %.2f, '
          'use soon %.2f, cost %.2f, other users %.2f, dish %.2f.' % (
            B['n_learned'], '' if B['n_learned'] == 1 else 's', w['preference'], w['pantry'], w['expiring'], w['cost'],
            w['others'], w.get('dish', 0.0)))


# a person's features
def _row_dot(A, M, u, r):
  return np.asarray(A[u].multiply(M[r]).sum(axis=1)).ravel()


def person_features(B, liked, disliked, cand):
  """The features both models need for a new person who only named recipes."""
  S, cand = B['S'], np.asarray(cand)
  liked, disliked = list(liked), list(disliked)
  n, k = S['n_items'], len(cand)
  zeros = lambda m: np.zeros(m, dtype=int)
  row = lambda items, w=None: sparse.csr_matrix(
    (np.ones(len(items)) if w is None else w, (zeros(len(items)), np.asarray(items, dtype=int))), shape=(1, n))
  h_like, h_dis = row(liked), row(disliked)
  u = zeros(k)
  X = {}
  X['pop_like_rate'] = (S['pop_liked'][cand] + 10 * S['prior']) / (S.get('pop_rated', S['pop_count'])[cand] + 10)
  X['pop_log_count'] = np.log1p(S['pop_count'][cand])
  end = S['item_first_day'].max()
  X['days_recipe_existed'] = end - S['item_first_day'][cand]
  base = cand.astype(np.int64) * 100000 - S['pool_day0']
  X['pop_era_log_count'] = np.log1p(np.searchsorted(S['pool_key'], base + end + 365) - np.searchsorted(S['pool_key'], base + end - 365))
  num = S['num']
  avg = num[liked + disliked].mean(axis=0)
  for j in range(num.shape[1]):
    X['r_num%d' % j] = num[cand, j]
    X['d_num%d' % j] = np.abs(num[cand, j] - avg[j])
  X['u_mean_rating'] = np.full(k, (5 * len(liked) + 2 * len(disliked)) / (len(liked) + len(disliked)))
  X['u_n_disliked'] = np.full(k, len(disliked))
  X['sim_ing_like'] = _row_dot(normalize(h_like @ S['ingr_t']).tocsr(), S['ingr_t'], u, cand)
  X['sim_ing_dis'] = _row_dot(normalize(h_dis @ S['ingr_t']).tocsr(), S['ingr_t'], u, cand)
  if 'tags_t' in S:
    X['sim_tag_like'] = _row_dot(normalize(h_like @ S['tags_t']).tocsr(), S['tags_t'], u, cand)
    X['sim_tag_dis'] = _row_dot(normalize(h_dis @ S['tags_t']).tocsr(), S['tags_t'], u, cand)
  Mu = sparse.csr_matrix(h_like @ S['Lc'].T)[u]
  lk = np.asarray(Mu.multiply(S['Lc'][:, cand].T).sum(axis=1)).ravel()
  rt = np.asarray(Mu.multiply(S['Ac'][:, cand].T).sum(axis=1)).ravel()
  X['cf_like_rate'] = (lk + 10 * S['prior']) / (rt + 10)
  X['cf_n'] = np.log1p(rt)
  pair = pd.DataFrame(X).astype(np.float32)
  timef = B['time_today'].iloc[cand].reset_index(drop=True)
  prior = np.array(liked + disliked, dtype=int)
  prior_y = np.r_[np.ones(len(liked)), np.zeros(len(disliked))]
  last = np.array(liked[-3:], dtype=int)
  T = {}
  for name, M in [('ing', S['ingr_t'])] + ([('tag', S['tags_t'])] if 'tags_t' in S else []):
    for tag, items, w in [('like', prior, (prior_y == 1).astype(float)), ('dis', prior, (prior_y == 0).astype(float)),
                          ('last3', last, np.ones(len(last)))]:
      prof = normalize(row(items, w) @ M).tocsr()
      T['c_%s_%s' % (name, tag)] = np.asarray(prof[u].multiply(M[cand]).sum(axis=1)).ravel()
  if B['auth'] is not None:
    a_prior, a = B['auth'][prior], B['auth'][cand]
    PA = sparse.csr_matrix((np.ones(len(prior)), (zeros(len(prior)), a_prior)), shape=(1, B['n_auth']))
    PAL = sparse.csr_matrix(((prior_y == 1).astype(float), (zeros(len(prior)), a_prior)), shape=(1, B['n_auth']))
    T['c_author_n'] = np.asarray(PA[u, a]).ravel()
    T['c_author_liked'] = np.asarray(PAL[u, a]).ravel()
  stats = pd.DataFrame({'r_n_before': float(len(prior)), 'r_mean_before': X['u_mean_rating'][0] if k else 0.0,
                        'r_frac_disliked_before': len(disliked) / len(prior), 'r_last3_mean': 5.0,
                        'r_days_since_prev': np.nan, 'r_frac_new_before': np.nan, 'r_mean_log_age_before': np.nan,
                        'r_mean_pop_before': np.log1p(S['pop_count'][prior]).mean()}, index=range(k))
  return pd.concat([pair, timef, pd.DataFrame(T).astype(np.float32), stats.astype(np.float32)], axis=1)


# constraints
_PART_WORDS = r'(clove|white|yolk|half|halves|leaf|leaves|floret|rib|stalk|fillet|heart|wedge|piece|chunk|kernel)s?'
_OTHER_PRODUCT = (r'\b(peanut|almond|apple|cocoa|coconut|cashew|hazelnut|nut|pumpkin|sesame|soy|rice|oat|hemp|'
                  r'chocolate|condensed|evaporated|powdered|dried|cream of)\b')
STAPLE_TEXT = r'(kosher |sea |table )?salt|(fresh |freshly )?(ground )?(black )?pepper|(warm |cold |hot |boiling )?water|.*oil|cooking spray|ice( cubes?)?'


def norm_text(s):
  """an ingredient string as the rules read it: lower case, letters, hyphens and single spaces"""
  return ' '.join(re.sub(r'[^a-z\- ]', ' ', str(s).lower()).split())


def text_uses(term, s):
  """The pantry rule on any ingredient string."""
  term, s = norm_text(term), norm_text(s)
  return (re.search(r'(^|\s)' + re.escape(term) + r'(e?s)?(\s' + _PART_WORDS + r')?$', s) is not None
          and not re.search(_OTHER_PRODUCT, s.replace(term, '')))


def canonical(B, s):
  """The column of an ingredient string from Food.com's dictionary, or None."""
  return B.get('ingr_dict', {}).get(' '.join(str(s).lower().split()))


def pantry_matches(B, term):
  """Columns a pantry item matches ("spinach" -> "baby spinach", but "peanut butter" is not "butter")."""
  cache = B['match_cache']
  if term not in cache:
    pattern = r'(^|\s)' + re.escape(term) + r'(\s' + _PART_WORDS + r')?$'
    cols = [j for j, nm in enumerate(B['col_name']) if re.search(pattern, nm) and not re.search(_OTHER_PRODUCT, nm.replace(term, ''))]
    j = canonical(B, term)
    cache[term] = np.array(sorted(set(cols) | ({j} if j is not None else set())), dtype=int)
  return cache[term]


def dropped_ingredients(raw_lists, clean_cols, ingr_dict, price_of, staple_names=()):
  """Original ingredient strings a recipe's cleaned list lacks, with their prices."""
  rows, names, index = [], [], {}
  for r, (raw, cols) in enumerate(zip(raw_lists, clean_cols)):
    cols = set(cols)
    for s in raw:
      key = ' '.join(str(s).lower().split())
      if ingr_dict.get(key) in cols or key in staple_names or re.fullmatch(STAPLE_TEXT, norm_text(key)):
        continue
      if key not in index:
        index[key] = len(names); names.append(key)
      rows.append((r, index[key]))
  r_idx, c_idx = (np.array(x, dtype=int) for x in zip(*rows)) if rows else (np.zeros(0, int), np.zeros(0, int))
  M = sparse.csr_matrix((np.ones(len(rows)), (r_idx, c_idx)), shape=(len(raw_lists), len(names)))
  return M, np.array(names, dtype=object), np.array([price_of(s) for s in names], dtype=float)


def _extra_covered(B, terms):
  """which dropped original strings (dropped_ingredients) a pantry item covers; None for a bundle without them"""
  if B.get('extra_01') is None:
    return None
  covered = np.zeros(len(B['extra_names']), bool)
  cache = B.setdefault('extra_cache', {})
  for item, _, _ in terms:
    if item not in cache:
      cache[item] = np.array([text_uses(item, s) for s in B['extra_names']], dtype=bool)
    covered |= cache[item]
  return covered


def nutrition_ok(calories, protein_g):
  """False where Food.com's per-serving nutrition is for the whole recipe (over 2,000 kcal or 120 g protein)"""
  return ~((np.asarray(calories) > 2000) | (np.asarray(protein_g) > 120))


def _check_limits(B, cost, budget, max_minutes, min_protein_g, max_calories, min_servings=None):
  n = len(B['recipe_name'])
  ok = B.get('nutrition_ok', np.ones(n, bool))
  return {'min_servings': ~(B['servings'] < min_servings) if min_servings is not None else np.ones(n, bool),
          'budget': cost <= budget + 1e-9 if budget is not None else np.ones(n, bool),
          'max_minutes': B['minutes'] <= max_minutes if max_minutes is not None else np.ones(n, bool),
          'min_protein_g': (B['protein_g'] >= min_protein_g) & ok if min_protein_g is not None else np.ones(n, bool),
          'max_calories': (B['calories'] <= max_calories) & ok if max_calories is not None else np.ones(n, bool)}


def _needed_value(B, limit, cost):
  ok = B.get('nutrition_ok', np.ones(len(B['recipe_name']), bool))
  return {'budget': cost, 'max_minutes': B['minutes'], 'min_protein_g': np.where(ok, B['protein_g'], -np.inf),
          'max_calories': np.where(ok, B['calories'], np.inf), 'min_servings': np.nan_to_num(B['servings'], nan=np.inf)}[limit]


def pareto_alternatives(res, skip):
  """Recipes no other fitting recipe beats on every part of the score at once (preference, kitchen, use soon, cost):
  the cheapest, the one using the most of the kitchen and the closest match, leaving out the first `skip` shown."""
  P = res['parts'][['preference', 'pantry', 'expiring', 'cost']].to_numpy(dtype=float) * np.array([1, 1, 1, -1])
  front = np.ones(len(P), bool)
  for i in range(0, len(P), 500):
    A = P[i:i + 500, None, :]
    front[i:i + 500] = ~((P[None] >= A).all(-1) & (P[None] > A).any(-1)).any(1)
  idx = np.flatnonzero(front)
  idx = idx[idx >= skip]
  if not len(idx):
    return []
  picks = [('cheapest', idx[np.argmin(res['cost'][idx])]), ('uses the most of your kitchen', idx[np.argmax(P[idx, 1])]),
           ('closest to your taste', idx[np.argmax(P[idx, 0])])]
  out, seen = [], set()
  for label, i in picks:
    if i not in seen:
      seen.add(i); out.append((label, int(i)))
  return out


def suggest_to_rate(B, exclude=(), n=6, pool=5000):
  """Recipes to ask a new person about: popular ones whose ratings are divided (Rashid et al. 2002), not too alike"""
  S = B['S']
  p = (S['pop_liked'] + 10 * S['prior']) / (S.get('pop_rated', S['pop_count']) + 10)
  score = np.log1p(S['pop_count']) * -(p * np.log(p) + (1 - p) * np.log(1 - p))
  out, tags = [], S['tags_t']
  for r in np.argsort(-score, kind='stable')[:pool]:
    if r in exclude:
      continue
    if out and (tags[out] @ tags[r].T).toarray().max() >= 0.5:
      continue
    out.append(int(r))
    if len(out) == n:
      break
  return out


def _profiles_path(B):
  return os.path.join(os.path.dirname(B['feedback_path']), 'profiles.json') if B.get('feedback_path') else None


def save_profile(B, who, values):
  """Keep one person's inputs between sessions (in profiles.json next to the models, or in memory)"""
  path = _profiles_path(B)
  profiles = json.load(open(path, encoding='utf-8')) if path and os.path.exists(path) else B.setdefault('_profiles', {})
  profiles[who] = values
  if path:
    json.dump(profiles, open(path, 'w', encoding='utf-8'), indent=1)
  B['_profiles'] = profiles


def load_profile(B, who):
  path = _profiles_path(B)
  profiles = json.load(open(path, encoding='utf-8')) if path and os.path.exists(path) else B.get('_profiles', {})
  return profiles.get(who)


def _suggest_relaxations(B, allowed, cost, request):
  limits = _check_limits(B, cost, *(request[k] for k in ['budget', 'max_minutes', 'min_protein_g', 'max_calories', 'min_servings']))
  active = [k for k in limits if request[k] is not None]
  out = []
  for size in [1, 2]:
    for relax in itertools.combinations(active, size):
      ok = allowed.copy()
      for k in active:
        if k not in relax:
          ok &= limits[k]
      if not ok.any():
        continue
      change = np.zeros(len(allowed))
      for k in relax:
        change += np.abs(_needed_value(B, k, cost) - request[k]) * ~limits[k] / RELAX_STEP[k]
      best = np.flatnonzero(ok)[np.argmin(change[ok])]
      out.append((change[best], {k: _needed_value(B, k, cost)[best] for k in relax}, B['recipe_name'][best]))
    if out:
      break
  return sorted(out, key=lambda t: t[0])


def rank_recipes(B, pantry, pref_fn, budget=None, diet=(), max_minutes=None, min_protein_g=None, max_calories=None,
                 min_servings=None, weights=None, max_candidates=3000):
  """The constraint-aware recommender: hard filter, then a weighted score."""
  w = dict(DEFAULT_WEIGHTS, **({} if weights is None else weights))
  I01 = B['ingredients_01']
  n = I01.shape[0]
  terms = [(item, pantry_matches(B, item), days) for item, days in pantry.items() if len(pantry_matches(B, item))]
  have = B['is_staple'].copy()
  used = np.zeros((n, len(terms)), bool)
  for t, (item, cols, days) in enumerate(terms):
    have[cols] = True
    used[:, t] = I01[:, cols].sum(axis=1).A.ravel() > 0
  cost = I01 @ (B['col_price'] * ~have)
  extra_covered = _extra_covered(B, terms)
  if extra_covered is not None:
    cost = cost + B['extra_01'] @ (B['extra_price'] * ~extra_covered)
  allowed = used.any(axis=1)
  for d in diet:
    allowed &= ~B['banned_by_diet'][d]
  request = dict(budget=budget, max_minutes=max_minutes, min_protein_g=min_protein_g, max_calories=max_calories,
                 min_servings=min_servings)
  feasible = allowed.copy()
  for ok in _check_limits(B, cost, budget, max_minutes, min_protein_g, max_calories, min_servings).values():
    feasible &= ok
  cand = np.flatnonzero(feasible)
  if len(cand) == 0:
    return {'feasible': 0, 'suggestions': _suggest_relaxations(B, allowed, cost, request), 'request': request}
  pantry_use = used[cand].sum(axis=1) / len(terms)
  if len(cand) > max_candidates:
    cand = cand[np.argsort(-pantry_use, kind='stable')[:max_candidates]]
    pantry_use = used[cand].sum(axis=1) / len(terms)
  urgency = np.array([1 / (1 + days) if days is not None else 0.0 for _, _, days in terms])
  expiring = used[cand] @ urgency / urgency.sum() if urgency.sum() > 0 else np.zeros(len(cand))
  like = pref_fn(cand)
  like_rank = pd.Series(like).rank(pct=True).values
  cost_share = cost[cand] / budget if budget else np.zeros(len(cand))
  others = B['community'][cand]
  dish = pd.Series(dish_scores(B, [item for item, _, _ in terms], cand)).rank(pct=True).values if B.get('dish_model') \
    else np.zeros(len(cand))
  score = (w['preference'] * like_rank + w['pantry'] * pantry_use + w['expiring'] * expiring - w['cost'] * cost_share
           + w['others'] * others + w['dish'] * dish)
  order = np.argsort(-score, kind='stable')
  cand = cand[order]
  parts = pd.DataFrame({'preference': like_rank, 'pantry': pantry_use, 'expiring': expiring, 'cost': cost_share,
                        'others': others, 'dish': dish}).iloc[order].reset_index(drop=True)
  return {'feasible': int(feasible.sum()), 'recipes': cand, 'score': score[order], 'like': like[order],
          'cost': cost[cand], 'have': have, 'terms': terms, 'used': used[cand], 'parts': parts, 'weights': w,
          'uses_expiring': (used[cand] & (urgency >= 0.25)).any(axis=1), 'request': request,
          'extra_covered': extra_covered}


# which dishes people suggest for these ingredients (learned from Reddit "what can I make with ..." posts)
def _words(s):
  import unicodedata
  s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower().replace("'", '')
  return re.sub(r'[^a-z\- ]', ' ', s).split()


def _phrases(text, vocab, max_n=3):
  """longest non-overlapping phrases of vocab in text, singular or plural on the last word"""
  t, out, i = _words(text), [], 0
  while i < len(t):
    for n in range(min(max_n, len(t) - i), 0, -1):
      w = t[i:i + n]
      alts = [w[-1], w[-1][:-1]] if w[-1].endswith('s') else [w[-1], w[-1] + 's']
      hit = next((' '.join(w[:-1] + [a]) for a in alts if ' '.join(w[:-1] + [a]) in vocab), None)
      if hit:
        out.append(hit); i += n
        break
    else:
      i += 1
  return out


def _all_phrases(text, vocab, max_n=3):
  """every phrase of vocab that text contains (all lengths, overlapping), singular or plural on the last word:
  "chicken fried rice" is a fried rice and a rice as well as a chicken fried rice"""
  t, out = _words(text), set()
  for n in range(1, max_n + 1):
    for i in range(len(t) - n + 1):
      w = t[i:i + n]
      for a in ([w[-1], w[-1][:-1]] if w[-1].endswith('s') else [w[-1], w[-1] + 's']):
        g = ' '.join(w[:-1] + [a])
        if g in vocab:
          out.add(g)
  return sorted(out)


def build_dish_model(requests, recipe_name, min_posts=5, C=0.5):
  """One logistic regression per dish suggested in min_posts+ requests, on the request's ingredients.
  requests: dicts with 'ingredients' (phrases) and 'dishes' (dish -> number of comments suggesting it)."""
  from sklearn.linear_model import LogisticRegression
  dn = pd.Series([d for q in requests for d in q['dishes']]).value_counts()
  dishes = [d for d in dn[dn >= min_posts].index]
  ing = {g: j for j, g in enumerate(sorted({g for q in requests for g in q['ingredients']}))}
  rows = [[ing[g] for g in q['ingredients'] if g in ing] for q in requests]
  X = sparse.csr_matrix((np.ones(sum(map(len, rows))), (np.repeat(np.arange(len(rows)), list(map(len, rows))),
                                                        np.concatenate([np.asarray(r, int) for r in rows]))),
                        shape=(len(rows), len(ing)))
  coef, icpt, kept = [], [], []
  for d in dishes:
    y = np.array([d in q['dishes'] for q in requests], int)
    if 0 < y.sum() < len(y):
      m = LogisticRegression(C=C, max_iter=500).fit(X, y)
      coef.append(m.coef_.ravel()); icpt.append(m.intercept_[0]); kept.append(d)
  pos = {d: j for j, d in enumerate(kept)}
  rd = [[pos[d] for d in _all_phrases(nm, pos)] for nm in recipe_name]     # a recipe counts as every dish its name holds
  recipe_dish = sparse.csr_matrix((np.ones(sum(map(len, rd))), (np.repeat(np.arange(len(rd)), list(map(len, rd))),
                                                                np.concatenate([np.asarray(r, int) for r in rd]))),
                                  shape=(len(rd), len(kept)))
  return {'dishes': kept, 'ingredients': ing, 'coef': np.array(coef, dtype=np.float32), 'intercept': np.array(icpt, np.float32),
          'recipe_dish': recipe_dish, 'n_requests': len(requests)}


def dish_probs(model, items):
  """P(dish | the kitchen) for every dish of the model; items: kitchen terms as typed"""
  ing = model['ingredients']
  js = sorted({ing[g] for it in items for g in [' '.join(_words(it))] + _phrases(it, ing, 4) if g in ing})
  z = model['intercept'] + (model['coef'][:, js].sum(axis=1) if js else 0.0)
  return 1 / (1 + np.exp(-z))


def dish_scores(B, items, cand):
  """for each candidate recipe: the probability of the most likely suggested dish its name contains (0 if none)"""
  m = B['dish_model']
  p = dish_probs(m, items)
  M = m['recipe_dish'][np.asarray(cand)].multiply(p.reshape(1, -1)).tocsr()
  return M.max(axis=1).toarray().ravel()


# recommend
def find_recipe(B, words):
  """Exact name, else the most-used recipe containing the phrase, else all the words."""
  q = ' '.join(str(words).lower().split())
  names = B['recipe_name']
  if '_exact' not in B:
    B['_exact'] = {}
    for r in np.argsort(-B['S']['pop_count'], kind='stable'):
      B['_exact'].setdefault(names[r], r)
    B['_padded'] = pd.Series([' %s ' % nm for nm in names])
    B['_found'] = {}
  if q in B['_exact']:
    return B['_exact'][q]
  if q not in B['_found']:
    padded, hits = B['_padded'], np.zeros(0, int)
    if q:
      hits = np.flatnonzero(padded.str.contains(' %s ' % q, regex=False).values)
      if not len(hits):
        ok = np.ones(len(padded), bool)
        for w in set(q.split()):
          ok &= padded.str.contains(' %s ' % w, regex=False).values
        hits = np.flatnonzero(ok)
    B['_found'][q] = hits[np.argmax(B['S']['pop_count'][hits])] if len(hits) else None
  return B['_found'][q]


def preference_parts(B, liked, disliked, cand):
  """The learned P(choose) x P(like), popularity, and similarity to the named recipes."""
  choice, like = B['choice_model'], B['like_model']
  X = person_features(B, liked, disliked, np.asarray(cand))
  return {'learned': choice.predict_proba(X[choice.feature_cols_])[:, 1] * like.predict_proba(X[list(like.feature_names_in_)])[:, 1],
          'popularity': np.log1p(B['S']['pop_count'][np.asarray(cand)]).astype(float),
          'taste': X['sim_tag_like'].values + X['sim_ing_like'].values - 0.5 * (X['sim_tag_dis'].values + X['sim_ing_dis'].values)}


def preference(B, liked, disliked, cand, taste_weight=None, popularity_share=None):
  """Weighted average of the ranks of the three signals of preference_parts."""
  tw = PREF_TASTE_WEIGHT if taste_weight is None else taste_weight
  ps = PREF_POPULARITY_SHARE if popularity_share is None else popularity_share
  rank = lambda v: pd.Series(v).rank(pct=True).values
  p = preference_parts(B, liked, disliked, cand)
  return (1 - tw) * ((1 - ps) * rank(p['learned']) + ps * rank(p['popularity'])) + tw * rank(p['taste'])


def recommend(B, likes, dislikes=(), pantry=None, taste_weight=None, weights=None, **limits):
  """Rank the recipes a new person can make."""
  liked = [r for r in (find_recipe(B, w) for w in likes) if r is not None]
  disliked = [r for r in (find_recipe(B, w) for w in dislikes) if r is not None]
  unknown = [w for w in list(likes) + list(dislikes) if find_recipe(B, w) is None]
  if not liked:
    return {'feasible': 0, 'liked': [], 'disliked': disliked, 'unknown': unknown, 'suggestions': [], 'request': {}}
  pref = lambda cand: preference(B, liked, disliked, cand, taste_weight)
  res = rank_recipes(B, pantry or {}, pref, weights=B['weights'] if weights is None else weights, **limits)
  if res['feasible']:
    keep = ~np.isin(res['recipes'], liked + disliked)
    res['feasible'] -= int((~keep).sum())
    for key in ['recipes', 'score', 'like', 'cost', 'used', 'uses_expiring']:
      res[key] = res[key][keep]
    res['parts'] = res['parts'][keep].reset_index(drop=True)
  res.update(liked=liked, disliked=disliked, unknown=unknown)
  return res


def card_html(B, r, res, i, because):
  name = B['recipe_name']
  terms_used = [(item, days) for (item, _, days), on in zip(res['terms'], res['used'][i]) if on]
  # explicit text colors: dark themes paint unstyled text light
  chips = ''.join('<span style="background:%s;color:#222;border-radius:10px;padding:0 7px;margin:1px;display:inline-block">%s</span>' % (
    ('#ffe2b8', html_lib.escape(item) + ' (soon)') if days is not None and days <= 3 else ('#e3f1e4', html_lib.escape(item)))
    for item, days in terms_used)
  I01 = B['ingredients_01']
  cols = I01.indices[I01.indptr[r]:I01.indptr[r + 1]]
  readable = B.get('display_name', B['col_name'])
  buy = [str(readable[j]) for j in cols if not res['have'][j]]
  if res.get('extra_covered') is not None:
    E = B['extra_01']
    buy += [B['extra_names'][k] for k in E.indices[E.indptr[r]:E.indptr[r + 1]] if not res['extra_covered'][k]]
  buy = ', '.join(buy) or 'nothing'
  why = 'similar to "%s"' % name[because] if because is not None else 'fits your pantry and limits'
  serves = '%d' % B['servings'][r] if np.isfinite(B['servings'][r]) else '?'
  nutr = ('%d g protein &middot; %d kcal' % (B['protein_g'][r], B['calories'][r])
          if 'nutrition_ok' not in B or B['nutrition_ok'][r] else 'nutrition is for the whole recipe')
  img =('<img src="%s" loading="lazy" style="display:block;width:100%%;height:85px;object-fit:cover">' % B['photo'][r]
         if B['photo'][r] else '<div style="height:85px;background:#eee"></div>')
  return ('<div style="border:1px solid #ddd;border-radius:8px;background:#fff;color:#222;font-size:13px;'
          'line-height:1.35;overflow:hidden">%s<div style="padding:6px 9px;color:#222">'
          '<div style="font-weight:600;font-size:14px"><a href="https://www.food.com/recipe/%d" target="_blank" '
          'style="color:#1a4f8b;text-decoration:none">%d. %s</a></div>'
          '<div style="color:#555;font-size:12px" title="%s">%d min &middot; serves %s &middot; %s</div>'
          '<div style="color:#222;margin-top:3px"><b style="color:#222">Why:</b> %s</div>'
          '<div style="color:#222;margin-top:2px"><b style="color:#222">From your kitchen:</b> %s</div>'
          '<div style="color:#222;margin-top:2px"><b style="color:#222">To buy:</b> %s (about $%.2f)</div>'
          '%s</div></div>') % (img, B['recipe_ids'][r], i + 1, html_lib.escape(name[r].capitalize()),
                               html_lib.escape(B['category'][r]), B['minutes'][r], serves, nutr,
                               html_lib.escape(why), chips or '-', html_lib.escape(buy), res['cost'][i], score_html(res, i))


PART_LABEL = {'preference': 'preference', 'pantry': 'kitchen', 'expiring': 'use soon', 'cost': 'cost',
              'others': 'other users', 'dish': 'suggested dish'}


def score_html(res, i):
  """why this recipe is at this place: each part of the score times its weight (the cost part counts against it)"""
  if 'parts' not in res or 'weights' not in res:
    return ''
  if res.get('_parts_of') is not res['parts']:
    res['_parts_np'], res['_parts_of'] = res['parts'][PARTS].to_numpy(dtype=float), res['parts']
  w, p = res['weights'], dict(zip(PARTS, res['_parts_np'][i]))
  terms =[('-' if k == 'cost' else '+', w[k] * p[k], PART_LABEL[k]) for k in PARTS if abs(w[k] * p[k]) >= 0.005]
  text = ' '.join('%s %.2f %s' % (sign if j or sign == '-' else '', v, label) for j, (sign, v, label) in enumerate(terms))
  return ('<div style="color:#555;margin-top:3px;font-size:12px"><b style="color:#555">Score %.2f</b> = %s</div>'
          % (res['score'][i], html_lib.escape(text.strip())))


def results_html(B, res, top_n=N_SHOWN, show_profile=True):
  name = B['recipe_name']
  liked, disliked = res['liked'], res['disliked']
  head = '<div style="font-size:13px;margin-bottom:6px"><b>You like:</b> %s%s</div>' % (
    html_lib.escape('; '.join(name[r] for r in liked)),
    ('<br><b>You dislike:</b> ' + html_lib.escape('; '.join(name[r] for r in disliked))) if disliked else '') if show_profile else ''
  if res.get('unknown'):
    head += '<div style="color:#a33;font-size:13px">Not found: %s</div>' % html_lib.escape(', '.join(res['unknown']))
  if res['feasible'] == 0:
    tips = ''.join('<li>%s (for example "%s")</li>' % (html_lib.escape(', '.join(
      '%s %s -> %.0f' % (k.replace('_', ' '), res['request'][k], v) for k, v in new.items())), html_lib.escape(example))
                   for _, new, example in res['suggestions'][:3])
    return head + '<p><b>No recipe meets every limit.</b> The smallest changes that would make one possible:</p><ul>%s</ul>' % tips
  top = res['recipes'] if top_n is None else res['recipes'][:top_n]
  tags_t = B['S']['tags_t']
  sims = (tags_t[liked] @ tags_t[top].T).toarray()
  cards = [card_html(B, r, res, i, liked[int(np.argmax(sims[:, i]))] if sims[:, i].max() >= 0.3 else None)
           for i, r in enumerate(top)]
  if top_n is not None or len(top) == res['feasible']:
    title = '%d recipes meet your limits; the best %d:' % (res['feasible'], len(top))
  else:
    title = ('%d recipes meet your limits. All %d ranked ones are shown, best first (when more recipes fit, the app '
             'ranks the ones that use the most of your kitchen).' % (res['feasible'], len(top)))
  grid = '<div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px">' + ''.join(cards) + '</div>'
  if len(top) > N_SHOWN:
    grid = '<div style="max-height:calc(100vh - 150px);overflow-y:auto;padding-right:6px">' + grid + '</div>'
  alt = pareto_alternatives(res, len(top)) if top_n is not None and len(res['recipes']) > len(top) else []
  if alt:
    grid += ('<div style="font-size:13px;margin-top:8px"><b>Other trade-offs</b> (nothing else that fits beats these on '
             'every part of the score): %s</div>') % '; '.join(
      '%s: <a href="https://www.food.com/recipe/%d" target="_blank">%s</a> (#%d, $%.2f to buy)' % (
        label, B['recipe_ids'][res['recipes'][i]], html_lib.escape(name[res['recipes'][i]]), i + 1, res['cost'][i])
      for label, i in alt)
  return head + '<div style="font-size:13px;margin-bottom:6px">%s</div>' % title + grid


# the web app
UP, DOWN = '\U0001F44D I would make this', '\U0001F44E Not for me'


def build_app(B, examples=EXAMPLES):
  os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
  import gradio as gr
  name = B['recipe_name']
  exact = lambda names: [name[find_recipe(B, nm)] for nm in names if find_recipe(B, nm) is not None]
  recipe_choices = list(dict.fromkeys([name[r] for r in np.argsort(-B['S']['pop_count'], kind='stable')[:5000]] +
                                      [x for ex in examples for x in exact(ex[0]) + exact(ex[1])]))
  kitchen_choices = B['kitchen_choices']
  hidden = [gr.update(visible=False, value=None)] * N_SHOWN

  def app_recommend(likes, dislikes, kitchen, expiring, budget, minutes, servings, protein, calories, diet, taste_weight,
                    show=SHOW_CHOICES[0], use_learned=True, *own_weights):
    weights = None if use_learned or not own_weights else dict(zip(PARTS, map(float, own_weights)))
    pantry = {k: None for k in (kitchen or [])}
    pantry.update({k: 2 for k in (expiring or [])})
    fail = lambda msg: ['<p>%s</p>' % msg, gr.update(choices=[], value=None), []] + hidden
    if not likes:
      return fail('Pick at least one recipe you like.')
    if not pantry:
      return fail('Pick at least one thing in your kitchen.')
    missing = [k for k in pantry if len(pantry_matches(B, k)) == 0]
    res = recommend(B, likes, dislikes or [], {k: v for k, v in pantry.items() if k not in missing}, taste_weight=taste_weight,
                    weights=weights, budget=budget, diet=list(diet or []), max_minutes=None if minutes >= NO_LIMIT['minutes'] else minutes,
                    min_servings=None if servings <= 1 else servings, min_protein_g=None if protein <= 0 else protein,
                    max_calories=None if calories >= NO_LIMIT['calories'] else calories)
    res['unknown'] = res.get('unknown', []) + missing
    if not res['liked']:
      return fail('None of the liked recipes were found; try other words.')
    if not res['feasible']:
      return [results_html(B, res, show_profile=False), gr.update(choices=[], value=None), []] + hidden
    top = res['recipes'][:N_SHOWN]
    shown = [{'item': int(r), 'shown_rank': i + 1, **{p: float(res['parts'][p].iloc[i]) for p in PARTS}} for i, r in enumerate(top)]
    titles = [name[r] for r in top]
    rates = [gr.update(visible=i < len(top), value=None, label='%d. %s' % (i + 1, titles[i]) if i < len(top) else '')
             for i in range(N_SHOWN)]
    n_show = SHOW_N.get(show, N_SHOWN)
    listed = [name[r] for r in (res['recipes'] if n_show is None else res['recipes'][:n_show])]
    return [results_html(B, res, n_show, show_profile=False), gr.update(choices=list(dict.fromkeys(listed)), value=titles[0]),
            shown] + rates

  def app_show(shown, *args):
    return app_recommend(*args) if shown else [gr.update()] * (3 + N_SHOWN)

  def profile_ids(likes, dislikes):
    ids = lambda names: ' '.join(str(B['recipe_ids'][r]) for r in (find_recipe(B, x) for x in names or []) if r is not None)
    return ids(likes), ids(dislikes)

  def move(names, likes, dislikes, liked):
    likes, dislikes = list(likes or []), list(dislikes or [])
    for nm in names:
      for lst in (likes, dislikes):
        if nm in lst:
          lst.remove(nm)
      (likes if liked[nm] else dislikes).append(nm)
    return (gr.update(choices=list(dict.fromkeys(recipe_choices + likes)), value=likes),
            gr.update(choices=list(dict.fromkeys(recipe_choices + dislikes)), value=dislikes))

  def app_rate(shown, likes, dislikes, *ratings):
    rated = [(s, rt == UP) for s, rt in zip(shown or [], ratings) if rt in (UP, DOWN)]
    if not rated:
      return gr.update(), gr.update(), 'Rate at least one recipe first. ' + learning_status(B)
    lk, ds = profile_ids(likes, dislikes)
    record_ratings(B, [{**s, 'liked': int(up), 'source': 'thumbs', 'likes': lk, 'dislikes': ds} for s, up in rated])
    ups = sum(up for _, up in rated)
    msg = ('Saved %d rating%s: %d up (added to your likes), %d down (added to your dislikes). Your list is updated. ' % (
      len(rated), '' if len(rated) == 1 else 's', ups, len(rated) - ups)) + learning_status(B)
    names = [name[s['item']] for s, _ in rated]
    return (*move(names, likes, dislikes, {name[s['item']]: up for s, up in rated}), msg)

  def app_read(recipe, note):
    """the taster's reading of the note, shown before anything changes"""
    if not recipe or not (note or '').strip():
      return 'Pick the recipe you cooked and write a sentence about it.', None, gr.update(visible=False), gr.update(visible=False)
    p = float(B['taster'].predict_proba(B['taster_vec'].transform([note]))[0, 1])
    liked = bool(p >= B['taster_thr'])
    sure = 'under 1%' if p < 0.01 else 'over 99%' if p > 0.99 else '%.0f%%' % (100 * p)
    msg = 'The taster reads this as **%s** (%s sure you liked it). Is that right?' % ('liked' if liked else 'disliked', sure)
    return (msg, {'recipe': recipe, 'liked': liked},
            gr.update(visible=True, value='Yes: add it to my %s' % ('likes' if liked else 'dislikes')),
            gr.update(visible=True, value='No: add it to my %s' % ('dislikes' if liked else 'likes')))

  def app_apply(pending, agree, likes, dislikes, shown):
    if not pending:
      return gr.update(), gr.update(), '', None, gr.update(visible=False), gr.update(visible=False)
    recipe, liked = pending['recipe'], pending['liked'] if agree else not pending['liked']
    r = find_recipe(B, recipe)
    if r is not None:
      s = next((s for s in shown or [] if s['item'] == r), {'item': int(r)})
      lk, ds = profile_ids(likes, dislikes)
      record_ratings(B, [{**s, 'liked': int(liked), 'source': 'note' if agree else 'note corrected', 'likes': lk, 'dislikes': ds}])
    msg = 'Added "%s" to the recipes you %s. The list is updated.' % (recipe, 'like' if liked else 'dislike')
    return (*move([recipe], likes, dislikes, {recipe: liked}), msg, None, gr.update(visible=False), gr.update(visible=False))

  profile_keys = ['likes', 'dislikes', 'kitchen', 'expiring', 'budget', 'minutes', 'servings', 'protein', 'calories', 'diet', 'taste']

  def app_save_profile(who, *values):
    if not (who or '').strip():
      return 'Type a name first.'
    save_profile(B, who.strip(), dict(zip(profile_keys, values)))
    return 'Saved the profile "%s". Load it next time with the same name.' % who.strip()

  def app_load_profile(who):
    p = load_profile(B, (who or '').strip())
    if not p:
      return ['No saved profile called "%s".' % (who or '')] + [gr.update()] * len(profile_keys)
    ups = [gr.update(choices=list(dict.fromkeys(recipe_choices + list(p['likes'] or []))), value=p['likes']),
           gr.update(choices=list(dict.fromkeys(recipe_choices + list(p['dislikes'] or []))), value=p['dislikes'])]
    ups += [gr.update(value=p[k]) for k in profile_keys[2:]]
    return ['Loaded "%s".' % who.strip()] + ups

  def app_suggest(likes, dislikes):
    named = {find_recipe(B, x) for x in list(likes or []) + list(dislikes or [])}
    names = [name[r] for r in suggest_to_rate(B, named)]
    return gr.update(choices=names, value=[], visible=True), gr.update(choices=names, value=[], visible=True), gr.update(visible=True)

  def app_add_suggested(up, down, likes, dislikes):
    both = set(up or []) & set(down or [])
    verdict = {**{nm: True for nm in up or [] if nm not in both}, **{nm: False for nm in down or [] if nm not in both}}
    return (*move(list(verdict), likes, dislikes, verdict),
            'Added %d to your likes and %d to your dislikes.' % (sum(verdict.values()), len(verdict) - sum(verdict.values())))

  with gr.Blocks(title='What should I cook?', fill_width=True) as app:
    with gr.Row(equal_height=True):
      with gr.Column(scale=5):
        gr.Markdown('<span style="font-size:1.35em;font-weight:700">What should I cook?</span>&ensp; Tell it what you like, '
                    'what is in your kitchen and your limits, then press **Recommend**. Rate the picks and it learns.')
      show_in = gr.Dropdown(SHOW_CHOICES, value=SHOW_CHOICES[0], label='How many picks to show', show_label=False,
                            container=False, scale=1, min_width=150)
      go = gr.Button('Recommend', variant='primary', size='lg', scale=1, min_width=160)
    shown_state = gr.State([])
    with gr.Row():
      with gr.Column(scale=3, min_width=320):
        with gr.Tabs():
          with gr.Tab('You'):
            likes_in = gr.Dropdown(recipe_choices, multiselect=True, allow_custom_value=True, label='Recipes you like',
                                   info='Type to search; any words from a recipe name work')
            dislikes_in = gr.Dropdown(recipe_choices, multiselect=True, allow_custom_value=True, label='Recipes you dislike (optional)')
            kitchen_in = gr.Dropdown(kitchen_choices, multiselect=True, allow_custom_value=True, label='In your kitchen')
            expiring_in = gr.Dropdown(kitchen_choices, multiselect=True, allow_custom_value=True,
                                      label='Use up soon (optional)', info='Picks that use these go first')
            examples_box = gr.Column()
          with gr.Tab('Limits'):
            budget_in = gr.Slider(0, 30, value=8, step=1, label='Budget for missing ingredients ($)')
            minutes_in = gr.Slider(10, NO_LIMIT['minutes'], value=60, step=5, label='Max time (minutes; far right = any)')
            servings_in = gr.Slider(1, 12, value=2, step=1, label='At least this many servings')
            protein_in = gr.Slider(0, 60, value=0, step=5, label='At least this much protein (g; 0 = any)')
            calories_in = gr.Slider(200, NO_LIMIT['calories'], value=NO_LIMIT['calories'], step=50,
                                    label='At most this many calories per recipe (far right = any)')
            diet_in = gr.CheckboxGroup(list(B['banned_by_diet']), label='Diet')
          with gr.Tab('Scoring'):
            taste_in = gr.Slider(0, 1, value=PREF_TASTE_WEIGHT, step=0.05,
                                 label='0 = what people like me choose, 1 = closest to the recipes I named')
            gr.Markdown('Diets and limits are rules: a recipe that breaks one is never shown. Every recipe that meets them '
                        'gets a score, and the highest scores are shown. The score adds up:\n'
                        '- **preference** x how likely you are to pick and like it (0 to 1, its rank among the recipes that fit)\n'
                        '- **kitchen** x the share of your kitchen it uses\n'
                        '- **use soon** x the share of the use-soon food it uses\n'
                        '- minus **cost** x the cost of what to buy, divided by your budget\n'
                        '- **other users** x what other app users thought of it (-1 to 1)\n'
                        '- **dish** x how often people on Reddit suggest this kind of dish for ingredients like yours '
                        '(0 to 1, its rank among the recipes that fit)\n\n'
                        'Each card shows its own sum.')
            learned_in = gr.Checkbox(True, label="Use the weights learned from everyone's ratings (untick to set your own)")
            weight_in = [gr.Slider(0, 3, value=round(float(B['weights'][p]), 1), step=0.1, label='%s weight' % lbl)
                         for p, lbl in zip(PARTS, ['Preference', 'Kitchen', 'Use soon', 'Cost', 'Other users', 'Dish'])]
          with gr.Tab('Rate'):
            gr.Markdown('Rate any of the top 6 picks, then save.')
            rate_in =[gr.Radio([UP, DOWN], label='%d.' % (i + 1), visible=False) for i in range(N_SHOWN)]
            rate_btn = gr.Button('Save ratings')
            rate_out = gr.Markdown(learning_status(B))
          with gr.Tab('Cooked'):
            cooked_in = gr.Dropdown([], label='Recipe you cooked')
            note_in = gr.Textbox(label='How was it?', lines=2, placeholder='e.g. "Way too salty and a bit dry, would not make it again"')
            send = gr.Button('Read my note')
            feedback_out = gr.Markdown()
            pending_state = gr.State(None)
            with gr.Row():
              agree_btn = gr.Button('Yes', visible=False)
              disagree_btn = gr.Button('No', visible=False)
          with gr.Tab('Profile'):
            with gr.Row():
              who_in = gr.Textbox(label='Your name', placeholder='to save your inputs and load them next time', scale=3)
              save_btn = gr.Button('Save', scale=1)
              load_btn = gr.Button('Load', scale=1)
            profile_out = gr.Markdown()
            suggest_btn = gr.Button('Not sure what to name? Suggest recipes to rate')
            sug_up = gr.CheckboxGroup([], label='I like these', visible=False)
            sug_down = gr.CheckboxGroup([], label='Not for me', visible=False)
            sug_add = gr.Button('Add to my lists', visible=False)
      with gr.Column(scale=5, min_width=320):
        results_out = gr.HTML('<p>Your recommendations will appear here.</p>')
    inputs = [likes_in, dislikes_in, kitchen_in, expiring_in, budget_in, minutes_in, servings_in, protein_in, calories_in,
              diet_in, taste_in]
    outputs = [results_out, cooked_in, shown_state] + rate_in
    with examples_box:
      gr.Examples([[exact(lk), exact(ds), kit, soon, bud, NO_LIMIT['minutes'] if mins is None else mins, serv, prot,
                    NO_LIMIT['calories'] if cal is None else cal, diet, PREF_TASTE_WEIGHT]
                   for lk, ds, kit, soon, bud, mins, serv, prot, cal, diet in examples],
                  inputs=inputs, label='Examples (click one, then Recommend)',
                  example_labels=EXAMPLE_LABELS if examples is EXAMPLES else [example_label(ex) for ex in examples])
    all_inputs = inputs + [show_in, learned_in] + weight_in
    go.click(app_recommend, all_inputs, outputs)
    show_in.change(app_show, [shown_state] + all_inputs, outputs)
    rate_btn.click(app_rate, [shown_state, likes_in, dislikes_in] + rate_in, [likes_in, dislikes_in, rate_out]).then(
      app_recommend, all_inputs, outputs)
    send.click(app_read, [cooked_in, note_in], [feedback_out, pending_state, agree_btn, disagree_btn])
    for btn, agree in [(agree_btn, True), (disagree_btn, False)]:
      btn.click(lambda pending, lk, ds, sh, a=agree: app_apply(pending, a, lk, ds, sh),
                [pending_state, likes_in, dislikes_in, shown_state],
                [likes_in, dislikes_in, feedback_out, pending_state, agree_btn, disagree_btn]).then(app_recommend, all_inputs, outputs)
    save_btn.click(app_save_profile, [who_in] + inputs, profile_out)
    load_btn.click(app_load_profile, who_in, [profile_out] + inputs)
    suggest_btn.click(app_suggest, [likes_in, dislikes_in], [sug_up, sug_down, sug_add])
    sug_add.click(app_add_suggested, [sug_up, sug_down, likes_in, dislikes_in], [likes_in, dislikes_in, profile_out])
  return app


def launch(bundle='recipe_app_bundle', inline=None, port=None):
  """Start the app from a saved bundle folder (or a bundle already in memory)."""
  B = load_bundle(bundle) if isinstance(bundle, str) else bundle
  in_notebook = 'ipykernel' in sys.modules
  inline = in_notebook if inline is None else inline
  app = build_app(B)
  kw = dict(height=1300) if inline else {}
  app.launch(share=False, inline=inline, inbrowser=not in_notebook, prevent_thread_lock=in_notebook, quiet=in_notebook,
             server_port=port, footer_links=[], **kw)
  return app


if __name__ == '__main__':
  here = os.path.dirname(os.path.abspath(__file__))
  folder = sys.argv[1] if len(sys.argv) > 1 else (here if os.path.exists(os.path.join(here, BUNDLE_FILE)) else 'recipe_app_bundle')
  t0 = time.time()
  print('loading the app from %s ...' % folder, flush=True)
  B = load_bundle(folder)
  print('loaded in %.0f s; %d ratings learned from so far. Opening the app in your browser (Ctrl+C to stop).'
        % (time.time() - t0, B['n_learned']), flush=True)
  launch(B, inline=False)
