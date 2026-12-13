# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dataset adapters for pref_lab: Food.com (from the Milestone 2 variables) and Allrecipes (Gao et al.)."""
import ast, os, re, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def kaggle_file(handle, f, tries=4):
  """Download one file of a Kaggle dataset."""
  import kagglehub
  for i in range(tries):
    try:
      return kagglehub.dataset_download(handle, path=f, force_download=i > 0)
    except Exception as e:
      print('  download of %s failed (%s), retrying' % (f, type(e).__name__))
  return os.path.join(kagglehub.dataset_download(handle), f)


def foodcom(ns, with_reviews=True):
  """ns = the notebook's variables after the Milestone 2 cells."""
  R = ns['ratings']
  data = {'ratings': pd.DataFrame({'user': R['user_id'].values, 'item': R['r'].values,
                                   'rating': R['rating'].values, 'date': R['date'].values}),
          'ingr': ns['ingredients_01'], 'tags': ns['tags_01'], 'num': ns['recipe_num'].astype(float)}
  review_vec = None
  if with_reviews:
    t = time.time()
    rev = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['review'])['review']
    rev = rev.fillna('').values[R.index.values]
    raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients', 'tags'])
    raw = raw.set_index('id').loc[ns['recipes']['id']]
    text = (raw['name'].fillna('') + ' ' + raw['ingredients'].fillna('') + ' ' + raw['tags'].fillna('')).values
    # TF-IDF + 100-d LSA of the review text
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    sample = np.random.default_rng(0).choice(len(rev), 200000, replace=False)
    vec = TfidfVectorizer(max_features=30000, min_df=5, stop_words='english', sublinear_tf=True, dtype=np.float32)
    svd = TruncatedSVD(n_components=100, random_state=0).fit(vec.fit_transform(rev[sample]))
    out = np.zeros((len(rev), 100), dtype=np.float32)
    for c0 in range(0, len(rev), 100000):
      out[c0:c0 + 100000] = normalize(svd.transform(vec.transform(rev[c0:c0 + 100000])))
    review_vec = {'vec': out, 'item_text': normalize(svd.transform(vec.transform(text))).astype(np.float32)}
    del rev
    print('review text: %d reviews, %d words -> 100 dimensions (%.0fs)' % (len(out), len(vec.vocabulary_), time.time() - t))
  return data, review_vec


def allrecipes():
  """Allrecipes core data (Gao et al. 2020) via kagglehub; only the core CSVs are downloaded (no images)."""
  import kagglehub
  files = ['core-data_recipe.csv', 'core-data-train_rating.csv', 'core-data-valid_rating.csv', 'core-data-test_rating.csv']
  paths = [kaggle_file('elisaxxygao/foodrecsysv1', f) for f in files]
  rec = pd.read_csv(paths[0], usecols=['recipe_id', 'recipe_name', 'ingredients', 'cooking_directions', 'nutritions'])
  ratings = pd.concat([pd.read_csv(p) for p in paths[1:]], ignore_index=True)
  item = pd.Series(np.arange(len(rec)), index=rec['recipe_id'])
  ratings = ratings[ratings['recipe_id'].isin(rec['recipe_id'])]
  data_r = pd.DataFrame({'user': ratings['user_id'].values, 'item': item[ratings['recipe_id']].values,
                         'rating': ratings['rating'].values,
                         'date': pd.to_datetime(ratings['dateLastModified'].str.strip(), format='ISO8601').values})
  ingr_text = rec['ingredients'].fillna('').str.replace('^', ' ', regex=False).str.lower()
  ingr = CountVectorizer(min_df=5, stop_words='english', binary=True, dtype=np.float32).fit_transform(ingr_text).tocsr()
  keys = ['calories', 'fat', 'sugars', 'sodium', 'protein', 'saturatedFat', 'carbohydrates']
  def nutr(s):
    try:
      d = ast.literal_eval(s)
      return [float(d.get(k, {}).get('amount', np.nan)) for k in keys]
    except Exception:
      return [np.nan] * len(keys)
  N = np.array([nutr(s) for s in rec['nutritions']])
  def minutes(s):
    m = re.search(r'Ready In\\n(.*?)\\n', s or '')
    if not m:
      return np.nan
    t = m.group(1)
    h = re.search(r'(\d+)\s*h', t); mm = re.search(r'(\d+)\s*m', t); d = re.search(r'(\d+)\s*d', t)
    return 1440 * int(d.group(1) if d else 0) + 60 * int(h.group(1) if h else 0) + int(mm.group(1) if mm else 0)
  mins = np.array([minutes(s) for s in rec['cooking_directions'].fillna('')])
  n_ingr = rec['ingredients'].fillna('').str.count(r'\^').values + 1
  num = np.c_[np.log1p(np.clip(N, 0, None)), np.log1p(np.clip(mins, 0, 1440)), n_ingr]
  num = np.where(np.isnan(num), np.nanmedian(num, axis=0), num)
  names = rec['recipe_name'].fillna('').values
  return {'ratings': data_r, 'ingr': ingr, 'tags': None, 'num': num, 'names': names}


def movielens_1m(folder=None):
  """MovieLens-1M (Harper and Konstan 2015), a control from another domain."""
  import io, zipfile, requests
  folder = folder or os.path.join(os.environ.get('KAGGLEHUB_CACHE', os.path.expanduser('~')), 'ml-1m')
  if not os.path.exists(os.path.join(folder, 'ratings.dat')):
    resp = requests.get('https://files.grouplens.org/datasets/movielens/ml-1m.zip', timeout=120)
    resp.raise_for_status()
    raw = resp.content
    zipfile.ZipFile(io.BytesIO(raw)).extractall(os.path.dirname(folder))
  r = pd.read_csv(os.path.join(folder, 'ratings.dat'), sep='::', engine='python', names=['user', 'movie', 'rating', 'ts'])
  mv = pd.read_csv(os.path.join(folder, 'movies.dat'), sep='::', engine='python', names=['movie', 'title', 'genres'],
                   encoding='latin-1')
  item = pd.Series(np.arange(len(mv)), index=mv['movie'])
  data_r = pd.DataFrame({'user': r['user'].values, 'item': item[r['movie']].values, 'rating': r['rating'].values,
                         'date': pd.to_datetime(r['ts'], unit='s').values})
  ingr = CountVectorizer(tokenizer=lambda s: s.split('|'), lowercase=False, token_pattern=None, binary=True,
                         dtype=np.float32).fit_transform(mv['genres']).tocsr()
  year = mv['title'].str.extract(r'\((\d{4})\)\s*$')[0].astype(float)
  num = np.c_[year.fillna(year.median()).values, mv['genres'].str.count(r'\|').values + 1].astype(float)
  return {'ratings': data_r, 'ingr': ingr, 'tags': None, 'num': num, 'names': mv['title'].values}


def hummus_interactions(ns, data_ratings, end='2018-12-20'):
  """HUMMUS (Bolz et al. 2023) entries for our recipes, as interactions without stars."""
  path = kaggle_file('raiyanahmed/hummus', 'pp_reviews.csv')
  hu = pd.read_csv(path, usecols=['member_id', 'recipe_id', 'last_modified_date'])
  rr = ns['recipe_row']
  hu = hu[hu['recipe_id'].isin(rr.index)]
  hu = pd.DataFrame({'user': hu['member_id'].values, 'item': rr[hu['recipe_id']].values, 'rating': np.nan,
                     'date': pd.to_datetime(hu['last_modified_date'], errors='coerce').dt.tz_localize(None).values})
  have = pd.MultiIndex.from_arrays([data_ratings['user'], data_ratings['item']])
  new = ~pd.MultiIndex.from_arrays([hu['user'], hu['item']]).isin(have)
  return hu[new & (hu['date'] <= end).values].reset_index(drop=True)


def foodcom_details(ns):
  """Servings, first photo and category of each of our recipes, from irkaal's Food.com crawl on Kaggle."""
  path = kaggle_file('irkaal/foodcom-recipes-and-reviews', 'recipes.parquet')
  d = pd.read_parquet(path, columns=['RecipeId', 'RecipeServings', 'Images', 'RecipeCategory'])
  d = d.dropna(subset=['RecipeId']).drop_duplicates('RecipeId').set_index(d['RecipeId'].dropna().astype(int).values)
  d = d.reindex(ns['recipes']['id'].values)
  photo = [x[0] if isinstance(x, np.ndarray) and len(x) else '' for x in d['Images']]
  return {'servings': d['RecipeServings'].values.astype(float), 'photo': np.array(photo, dtype=object),
          'category': d['RecipeCategory'].fillna('').values}
