# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Go/no-go pilot: can an LLM that reads a recipe the way a cook would predict how often it disappoints, better than the
TF-IDF content model of exp_risk.py (rating-level ROC AUC 0.61)?
  recipes  500 at random among recipes with 20+ ratings in the target-free pool (so their dislike rate is well measured)
  LLM      Gemini (REST API; the key from GEMINI_API_KEY, the Windows user environment, or --key-file), temperature 0,
           reads the name, description, ingredients, steps, time and servings, and returns P(a home cook rates it 3 stars
           or less) plus the likely problems. Only public Food.com recipe text is sent. Answers are cached in
           results/dev_work/llm_critic/answers.jsonl, so a rerun resumes.
  baseline the exp_risk.py content model (logistic regression on step text, ingredients, tags, numbers), fitted on every
           rated recipe except the 500
  metric   rating-level ROC AUC over the pool ratings of the 500 recipes (each rating gets its recipe's score), for each
           score and for their combination (logistic regression, 5-fold over recipes); paired bootstrap over recipes
  rule     scale up to the rarely rated recipes only if the LLM, alone or combined, beats the content model with an
           interval clear of zero
  --v2     the first run's model mostly named "missing ingredient quantities", which Food.com never lists; --v2 tells it so
           (answers_v2.jsonl, exp_llm_critic_v2.json)
usage: python exp_llm_critic.py [--n 500] [--model NAME] [--key-file PATH] [--workers 4] [--v2]"""
import argparse, ast, json, os, re, sys, time, threading, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=500)
ap.add_argument('--model', default=None)
ap.add_argument('--key-file', default=None)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--v2', action='store_true', help='tell the model that the site lists ingredient names without amounts')
args = ap.parse_args()
WORK = os.path.join(ROOT, 'results', 'dev_work', 'llm_critic')
SUF = '_v2' if args.v2 else ''
OUT = os.path.join(ROOT, 'results', 'exp_llm_critic%s.json' % SUF)
ANS = os.path.join(WORK, 'answers%s.jsonl' % SUF)
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
API = 'https://generativelanguage.googleapis.com/v1beta'


def api_key():
    k = os.environ.get('GEMINI_API_KEY')
    if not k and sys.platform == 'win32':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as h:
                k = winreg.QueryValueEx(h, 'GEMINI_API_KEY')[0]
        except OSError:
            k = None
    if not k and args.key_file:                          # a .env line GEMINI_API_KEY=..., or a file holding only the key
        lines = [l.strip() for l in open(args.key_file, encoding='utf-8') if l.strip() and not l.strip().startswith('#')]
        named = [l.split('=', 1)[1].strip().strip('"\'') for l in lines if re.match(r'(export\s+)?GEMINI_API_KEY\s*=', l)]
        k = named[0] if named else (lines[0] if len(lines) == 1 and '=' not in lines[0] else None)
    if not k:
        sys.exit('no Gemini key: set GEMINI_API_KEY (user environment) or pass --key-file')
    return k


KEY = api_key()
HDR = {'x-goog-api-key': KEY, 'Content-Type': 'application/json'}


def pick_model():
    """the newest stable 'flash' model that supports generateContent (override with --model)"""
    r = requests.get(API + '/models', headers=HDR, params={'pageSize': 1000}, timeout=30)
    r.raise_for_status()
    ms = [m for m in r.json().get('models', []) if 'generateContent' in m.get('supportedGenerationMethods', [])]
    names = [m['name'].split('/', 1)[1] for m in ms]
    ok = [n for n in names if 'flash' in n and not re.search(r'lite|image|tts|live|audio|exp|preview|thinking|\d{3}$', n)]
    ver = lambda n: tuple(float(x) for x in re.findall(r'(\d+(?:\.\d+)?)', n)[:1]) or (0.0,)
    log('models with generateContent: %d; stable flash: %s' % (len(names), ok))
    if not ok:
        sys.exit('no stable flash model found; pass --model (available: %s)' % names)
    return max(ok, key=ver)


MODEL = args.model or pick_model()
log('model:', MODEL)

# ---------------------------------------------------------------- recipes and their pool dislike rates
ns = load_env()
train, n_rec = ns['train'], ns['n_recipes']
pool = ns['pop_ratings'].drop(index=train.index)
pr, pdis = pool['r'].values, (pool['y'].values == -1).astype(float)
n_r = np.bincount(pr, minlength=n_rec).astype(float)
d_r = np.bincount(pr, pdis, minlength=n_rec)
BASE = d_r.sum() / n_r.sum()
rng = np.random.default_rng(0)
pilot =np.sort(rng.choice(np.where(n_r >= 20)[0], args.n, replace=False))
log('pilot: %d recipes with 20+ pool ratings (%d ratings, %.1f%% dislikes)' % (len(pilot), n_r[pilot].sum(), 100 * d_r[pilot].sum() / n_r[pilot].sum()))
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv')).set_index('id').loc[ns['recipes']['id'].values].reset_index()

# ---------------------------------------------------------------- baseline: the exp_risk.py content model
steps = raw['steps'].fillna('[]').map(lambda s: ' . '.join(ast.literal_eval(s)) if s.startswith('[') else s).str.lower()
desc = raw['description'].fillna('').str.lower()
rec = ns['recipes']
CUES = {'vague': r"to taste|as needed|a pinch|a dash|handful|a can\b|1 can\b|a package|1 package|a jar\b",
        'precise': r"candy thermometer|soft ball|hard ball|hard crack|thermometer|temper\b|meringue|souffle|custard|caramel",
        'dough': r"\byeast\b|\bknead|\brise\b|punch down|proof",
        'until': r"\buntil\b", 'overnight': r"overnight|refrigerate|chill|freeze|marinate",
        'bake': r"\bbake|\boven\b|preheat", 'microwave': r"microwave", 'crockpot': r"crock ?pot|slow cooker"}
dense = pd.DataFrame({'log_minutes': np.log1p(rec['minutes'].clip(0, 10 ** 5).values), 'n_steps': rec['n_steps'].values,
                      'n_ingredients': rec['n_ingredients'].values, 'log_step_words': np.log1p(steps.str.split().str.len().values),
                      'log_desc_words': np.log1p(desc.str.split().str.len().fillna(0).values),
                      'year': pd.to_datetime(raw['submitted']).dt.year.values})
for c, p in CUES.items():
    dense['cue_' + c] = np.log1p(steps.str.count(p).values)
nut = np.log1p(np.clip(np.asarray(ns['nutrition'], dtype=float), 0, None))
for j in range(nut.shape[1]):
    dense['nut_%d' % j] = nut[:, j]
Xs = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32).fit_transform(steps.values)
Xd = sparse.csr_matrix(StandardScaler().fit_transform(dense.fillna(dense.median()).values).astype(np.float32))
X = sparse.hstack([Xs, sparse.csr_matrix(ns['ingredients_tfidf']), sparse.csr_matrix(ns['tags_tfidf']), Xd]).tocsr()
fit_on = np.setdiff1d(np.where(n_r > 0)[0], pilot)
Xi = X[np.r_[fit_on, fit_on]]
yi = np.r_[np.ones(len(fit_on)), np.zeros(len(fit_on))]
wi = np.r_[d_r[fit_on], n_r[fit_on] - d_r[fit_on]]
content = LogisticRegression(C=0.03, solver='liblinear', max_iter=300).fit(Xi[wi > 0], yi[wi > 0], sample_weight=wi[wi > 0])
p_content = content.predict_proba(X[pilot])[:, 1]
log('content model fitted on %d other recipes' % len(fit_on))

# ---------------------------------------------------------------- the LLM critic
PROMPT = """You are an experienced home cook and recipe tester. Read this recipe from a recipe-sharing website and judge how it
will turn out for an ordinary home cook who follows it as written. Think about flavor and seasoning, balance, ratios,
technique, cooking times and temperatures, whether the steps are clear and complete, and how forgiving the recipe is.
{note}
Recipe: {name}
Description: {desc}
Time: {minutes} minutes
Ingredients: {ingredients}
Steps:
{steps}

Return JSON with:
  "p_disappoint": the probability (0 to 1) that a home cook who makes it rates it 3 stars or fewer out of 5
                  (on this website about {base:.0%} of ratings are 3 stars or fewer),
  "problems": up to 3 short phrases naming the most likely problems (empty if none)."""
NOTE = ('''This website stores only the names of the ingredients, never their amounts, for every recipe; the cook who
made it saw the amounts. Do not count missing amounts as a problem; judge the dish, the method and what the steps say.
''' if args.v2 else '')
SCHEMA = {'type': 'OBJECT', 'properties': {'p_disappoint': {'type': 'NUMBER'}, 'problems': {'type': 'ARRAY', 'items': {'type': 'STRING'}}},
          'required': ['p_disappoint', 'problems']}


def prompt_of(r):
    row = raw.iloc[r]
    st = ast.literal_eval(row['steps']) if str(row['steps']).startswith('[') else [str(row['steps'])]
    ing = ast.literal_eval(row['ingredients']) if str(row['ingredients']).startswith('[') else [str(row['ingredients'])]
    desc_ = '' if pd.isna(row['description']) else str(row['description'])[:600].strip()
    return PROMPT.format(name=row['name'], desc=desc_ or '(none)', minutes=row['minutes'], ingredients=', '.join(ing), base=BASE, note=NOTE,
                         steps='\n'.join('%d. %s' % (i + 1, s) for i, s in enumerate(st))[:4000])


done = {}
if os.path.exists(ANS):
    for line in open(ANS, encoding='utf-8'):
        d = json.loads(line)
        if d.get('model') == MODEL and 'p' in d:
            done[d['r']] = d
lock = threading.Lock()


def ask(r):
    body = {'contents': [{'role': 'user', 'parts': [{'text': prompt_of(r)}]}],
            'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': SCHEMA}}
    wait = 5
    for attempt in range(8):
        try:
            resp = requests.post('%s/models/%s:generateContent' % (API, MODEL), headers=HDR, json=body, timeout=120)
        except requests.RequestException:
            time.sleep(wait); wait = min(wait * 2, 120); continue
        if resp.status_code in (429, 500, 503):
            time.sleep(wait); wait = min(wait * 2, 120); continue
        if resp.status_code != 200:
            return dict(r=int(r), model=MODEL, error=resp.status_code, detail=resp.text[:300])
        try:
            js = resp.json()
            out = json.loads(js['candidates'][0]['content']['parts'][0]['text'])
            usage = js.get('usageMetadata', {})
            return dict(r=int(r), model=MODEL, p=float(out['p_disappoint']), problems=out.get('problems', []),
                        tokens_in=usage.get('promptTokenCount'), tokens_out=usage.get('candidatesTokenCount'))
        except (KeyError, IndexError, ValueError) as e:
            return dict(r=int(r), model=MODEL, error='parse', detail=str(e)[:200])
    return dict(r=int(r), model=MODEL, error='retries')


todo = [r for r in pilot if int(r) not in done]
log('asking %d recipes (%d cached)' % (len(todo), len(done)))
n_err = 0
with ThreadPoolExecutor(args.workers) as ex, open(ANS, 'a', encoding='utf-8') as f:
    for i, d in enumerate(ex.map(ask, todo)):
        with lock:
            f.write(json.dumps(d) + '\n'); f.flush()
        if 'p' in d:
            done[d['r']] = d
        else:
            n_err += 1
            if n_err <= 3:
                log('  error:', d)
            if n_err >= 20 and n_err > 0.5 * (i + 1):
                sys.exit('too many errors; stopping')
        if (i + 1) % 50 == 0:
            log('  %d / %d answered' % (i + 1, len(todo)))
have = np.array([int(r) in done for r in pilot])
log('answers for %d of %d recipes' % (have.sum(), len(pilot)))
P = pilot[have]
p_llm = np.array([done[int(r)]['p'] for r in P])
p_con = p_content[have]

# ---------------------------------------------------------------- evaluation
yy = lambda idx: np.r_[np.ones(len(idx)), np.zeros(len(idx))]
ww = lambda idx: np.r_[d_r[idx], n_r[idx] - d_r[idx]]


def rauc(idx, s):
    return roc_auc_score(yy(idx), np.r_[s, s], sample_weight=ww(idx))


lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
Z = np.c_[lg(p_con), lg(p_llm)]
p_both = np.zeros(len(P))
for a, b in KFold(5, shuffle=True, random_state=0).split(P):
    m = LogisticRegression(C=1.0).fit(np.r_[Z[a], Z[a]], yy(P[a]), sample_weight=ww(P[a]))
    p_both[b] = m.predict_proba(Z[b])[:, 1]
S = {'content model': p_con, 'LLM critic': p_llm, 'both': p_both}
res = dict(model=MODEL, n=int(len(P)), ratings=float(n_r[P].sum()), auc={k: float(rauc(P, s)) for k, s in S.items()}, diffs={},
           spearman_llm_content=float(pd.Series(p_llm).corr(pd.Series(p_con), method='spearman')),
           tokens_in=float(np.nansum([done[int(r)].get('tokens_in') or np.nan for r in P])),
           tokens_out=float(np.nansum([done[int(r)].get('tokens_out') or np.nan for r in P])))
for k, v in res['auc'].items():
    log('rating-level ROC AUC, %-14s %.4f' % (k, v))
bs = {k: [] for k in ('LLM critic', 'both')}
for _ in range(1000):
    s = rng.integers(0, len(P), len(P))
    base = rauc(P[s], p_con[s])
    for k in bs:
        bs[k].append(rauc(P[s], S[k][s]) - base)
for k, v in bs.items():
    res['diffs'][k + ' - content model'] = [res['auc'][k] - res['auc']['content model'], float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    log('%-12s minus content model %+.4f [%+.4f, %+.4f]' % (k, *res['diffs'][k + ' - content model']))
probs = pd.Series([p for r in P for p in done[int(r)].get('problems', [])]).str.lower().value_counts()
res['top_problems'] = probs.head(25).to_dict()
log('most named problems:', probs.head(12).to_dict())
res['minutes'] = (time.time() - T0) / 60
json.dump(res, open(OUT, 'w'), indent=1, default=float)
log('done')
