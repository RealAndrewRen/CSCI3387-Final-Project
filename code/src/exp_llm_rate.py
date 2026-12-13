# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Milestone 3 feedback: can a large language model, asked directly, predict a person's ratings in M4's set-up?
  data     M4's test examples: the same 600 random test users (seed 0) and all their target ratings (12,218), so the
           scores are paired with XGBoost's and comparable with M4's; plus 150 validation users, only to choose the weight
           of a blend with XGBoost
  prompt   one request per user: their 10 history recipes with stars (M4's history text), then every candidate (name and
           ingredients, M4's candidate text), and the question M4 is asked, answered as a probability for each
           candidate. --numbers adds what M4's best variant reads: the user's mean and number of 1-3 star ratings, and
           each candidate's rating count and like rate among other users (Milestone 2's feature values)
  LLM      --backend gemini: Gemini (REST API, key from GEMINI_API_KEY or the Windows user environment), temperature 0,
           JSON output. --backend claude: the claude command (Claude Code in print mode, claude-opus-5-5, medium effort,
           no tools, a plain system prompt, an empty folder: the set-up of exp_llm_baseline.py), JSON-schema output.
           Only public Food.com data is sent: recipe names, ingredients and the anonymous users' stars. Answers are
           cached in results/dev_work/llm_rate/, so a rerun resumes.
  metrics  pooled and per-user ROC AUC, paired user-bootstrap differences with XGBoost (Milestone 2's, as in tab:m4)
usage: python exp_llm_rate.py [--backend gemini|claude] [--numbers] [--model NAME] [--workers 6] [--users N] [--val-users N]
Claude runs use --workers 1: parallel claude commands race on the CLI's own config file."""
import argparse, ast, json, os, re, subprocess, sys, time, threading, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from sklearn.metrics import roc_auc_score
from dev_env import load_env, ROOT

warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='gemini', choices=['gemini', 'claude'])
ap.add_argument('--numbers', action='store_true')
ap.add_argument('--model', default=None)
ap.add_argument('--workers', type=int, default=6)
ap.add_argument('--users', type=int, default=600, help='test users (fewer for a pilot)')
ap.add_argument('--val-users', type=int, default=None, help='validation users for the blend weight (default 150; 5 in a pilot)')
args = ap.parse_args()
CLAUDE = args.backend == 'claude'
VAR = ('claude_' if CLAUDE else '') + ('numbers' if args.numbers else 'plain') + ('' if args.users == 600 else '_pilot')
WORK = os.path.join(ROOT, 'results', 'dev_work', 'llm_rate')
os.makedirs(WORK, exist_ok=True)
ANS = os.path.join(WORK, 'answers_%s.jsonl' % VAR)
OUT = os.path.join(ROOT, 'results', 'exp_llm_rate_%s.json' % VAR)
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
            pass
    if not k:
        sys.exit('no Gemini key: set GEMINI_API_KEY')
    return k


HDR = {} if CLAUDE else {'x-goog-api-key': api_key(), 'Content-Type': 'application/json'}


def pick_model():
    """the newest stable 'flash' model with generateContent (the critic experiment's rule)"""
    r = requests.get(API + '/models', headers=HDR, params={'pageSize': 1000}, timeout=30)
    r.raise_for_status()
    names = [m['name'].split('/', 1)[1] for m in r.json().get('models', [])
             if 'generateContent' in m.get('supportedGenerationMethods', [])]
    ok = [n for n in names if 'flash' in n and not re.search(r'lite|image|tts|live|audio|exp|preview|thinking|\d{3}$', n)]
    ver = lambda n: tuple(float(x) for x in re.findall(r'(\d+(?:\.\d+)?)', n)[:1]) or (0.0,)
    if not ok:
        sys.exit('no stable flash model; pass --model')
    return max(ok, key=ver)


MODEL = args.model or ('claude-opus-5-5' if CLAUDE else pick_model())
log('model:', MODEL, '| variant:', VAR)

# ---------------------------------------------------------------- M4's texts, users and examples
ns = load_env()
recipes, history, test, train = ns['recipes'], ns['history'], ns['test'], ns['train']
rt = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients']).set_index('id').loc[recipes['id']]
recipe_name = rt['name'].fillna('').str.split().str.join(' ').values
recipe_ingr = [', '.join(ast.literal_eval(s)) for s in rt['ingredients']]
history_text = {u: '\n'.join('- ' + recipe_name[r] + ': ' + str(s) + ' stars' for r, s in zip(h['r'], h['rating']))
                for u, h in history.groupby('u')}
m4_users = np.random.default_rng(0).choice(np.unique(test['u']), 600, replace=False)[:args.users]
val_rows = train.iloc[ns['val_idx']]
n_val = args.val_users if args.val_users is not None else (150 if args.users == 600 else 5)
val_users = np.random.default_rng(1).choice(np.unique(val_rows['u']), n_val, replace=False)
feat = {}
for X, T in [(ns['X_train_df'], train), (ns['X_test_df'], test)]:
    for key in zip(T['u'].values, T['r'].values, X['u_mean_rating'].values, X['u_n_disliked'].values,
                   X['pop_like_rate'].values, X['pop_log_count'].values):
        feat[key[:2]] = key[2:]


def prompt_of(u, rs):
    q = 'A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + history_text[u]
    if args.numbers:
        mean, n_dis = feat[(u, rs[0])][:2]
        q += '\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (mean, n_dis)
    q += '\n\nLater, the same user cooked and rated each of these new recipes:\n'
    for i, r in enumerate(rs, 1):
        q += '\n%d. %s\n   Ingredients: %s' % (i, recipe_name[r], recipe_ingr[r])
        if args.numbers:
            like_rate, log_count = feat[(u, r)][2:]
            q += '\n   Other users rated this recipe %d times, and about %d%% of them gave it 4 or 5 stars.' % (
                round(np.expm1(log_count)), round(100 * like_rate))
    q += ('\n\nFor each new recipe, will this user rate it 4 or 5 stars? Give the probability (0 to 1) that they do, '
          'one entry per recipe, using its number.')
    return q


SCHEMA = {'type': 'OBJECT', 'properties': {'answers': {'type': 'ARRAY', 'items': {
    'type': 'OBJECT', 'properties': {'n': {'type': 'INTEGER'}, 'p': {'type': 'NUMBER'}}, 'required': ['n', 'p']}}},
    'required': ['answers']}
done, lock = {}, threading.Lock()
if os.path.exists(ANS):
    for line in open(ANS, encoding='utf-8'):
        d = json.loads(line)
        if d.get('model') == MODEL and 'p' in d:
            done[(d['split'], d['u'])] = d


CLI_SCHEMA = {'type': 'object', 'properties': {'answers': {'type': 'array', 'items': {
    'type': 'object', 'properties': {'n': {'type': 'integer'}, 'p': {'type': 'number'}}, 'required': ['n', 'p']}}},
    'required': ['answers']}
EMPTY = os.path.join(ROOT, 'results', 'llm_baseline', 'empty_dir')


def ask_claude(job):
    """the same prompt through the claude command, as in exp_llm_baseline.ask_claude_cli"""
    split, u, rs = job
    os.makedirs(EMPTY, exist_ok=True)
    cmd = ['claude', '-p', '--tools', '', '--model', MODEL, '--effort', 'medium', '--output-format', 'json',
           '--json-schema', json.dumps(CLI_SCHEMA), '--no-session-persistence',
           '--system-prompt', 'You are Claude, a helpful assistant.', prompt_of(u, rs)]
    for attempt in range(3):
        try:
            p = subprocess.run(cmd, cwd=EMPTY, capture_output=True, text=True, encoding='utf-8', timeout=900)
        except subprocess.TimeoutExpired:
            continue
        if p.returncode != 0:
            detail = (p.stderr or p.stdout)[-300:]
            if re.search(r'rate.?limit|overloaded|529|429', detail, re.I):
                time.sleep(60 * (attempt + 1)); continue
            return dict(split=split, u=int(u), model=MODEL, error='cli', detail=detail)
        try:
            obj = json.loads(p.stdout)
            ans = obj.get('structured_output')
            if ans is None:
                ans = json.loads(re.sub(r'^```(json)?|```$', '', obj.get('result', '').strip()).strip())
            got = {int(a['n']): float(a['p']) for a in ans['answers']}
        except (KeyError, ValueError, TypeError) as e:
            return dict(split=split, u=int(u), model=MODEL, error='parse', detail=str(e)[:200])
        if sorted(got) != list(range(1, len(rs) + 1)):
            return dict(split=split, u=int(u), model=MODEL, error='count', detail='%d of %d' % (len(got), len(rs)))
        usage = obj.get('usage', {})
        return dict(split=split, u=int(u), model=MODEL, r=[int(r) for r in rs], p=[got[i] for i in range(1, len(rs) + 1)],
                    tokens_in=(usage.get('input_tokens') or 0) + (usage.get('cache_read_input_tokens') or 0)
                    + (usage.get('cache_creation_input_tokens') or 0),
                    tokens_out=usage.get('output_tokens'), tokens_think=None)
    return dict(split=split, u=int(u), model=MODEL, error='retries')


def ask(job):
    if CLAUDE:
        return ask_claude(job)
    split, u, rs = job
    body ={'contents': [{'role': 'user', 'parts': [{'text': prompt_of(u, rs)}]}],
            'generationConfig': {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': SCHEMA}}
    wait = 5
    for _ in range(8):
        try:
            resp = requests.post('%s/models/%s:generateContent' % (API, MODEL), headers=HDR, json=body, timeout=180)
        except requests.RequestException:
            time.sleep(wait); wait = min(2 * wait, 120); continue
        if resp.status_code in (429, 500, 503):
            time.sleep(wait); wait = min(2 * wait, 120); continue
        if resp.status_code != 200:
            return dict(split=split, u=int(u), model=MODEL, error=resp.status_code, detail=resp.text[:300])
        try:
            js = resp.json()
            out = json.loads(js['candidates'][0]['content']['parts'][0]['text'])['answers']
            got = {int(a['n']): float(a['p']) for a in out}
            if sorted(got) != list(range(1, len(rs) + 1)):
                return dict(split=split, u=int(u), model=MODEL, error='count', detail='%d of %d' % (len(got), len(rs)))
            usage = js.get('usageMetadata', {})
            return dict(split=split, u=int(u), model=MODEL, r=[int(r) for r in rs], p=[got[i] for i in range(1, len(rs) + 1)],
                        tokens_in=usage.get('promptTokenCount'), tokens_out=usage.get('candidatesTokenCount'),
                        tokens_think=usage.get('thoughtsTokenCount'))
        except (KeyError, IndexError, ValueError, TypeError) as e:
            return dict(split=split, u=int(u), model=MODEL, error='parse', detail=str(e)[:200])
    return dict(split=split, u=int(u), model=MODEL, error='retries')


jobs = [('test', u, test['r'].values[test['u'].values == u]) for u in m4_users] + \
       [('val', u, val_rows['r'].values[val_rows['u'].values == u]) for u in val_users]
todo = [j for j in jobs if (j[0], int(j[1])) not in done]
log('%d users to ask (%d cached); example prompt:\n%s' % (len(todo), len(done), prompt_of(*jobs[0][1:])[:1500]))
n_err = 0
with ThreadPoolExecutor(args.workers) as ex, open(ANS, 'a', encoding='utf-8') as f:
    for i, d in enumerate(ex.map(ask, todo)):
        with lock:
            f.write(json.dumps(d) + '\n'); f.flush()
        if 'p' in d:
            done[(d['split'], d['u'])] = d
        else:
            n_err += 1
            if n_err <= 5:
                log('  error:', d)
            if n_err >= 20 and n_err > 0.3 * (i + 1):
                sys.exit('too many errors; stopping')
        if (i + 1) % 50 == 0:
            tin = sum(v.get('tokens_in') or 0 for v in done.values()); tout = sum((v.get('tokens_out') or 0) + (v.get('tokens_think') or 0) for v in done.values())
            log('  %d / %d users; tokens so far: %.2fM in, %.2fM out' % (i + 1, len(todo), tin / 1e6, tout / 1e6))

# ---------------------------------------------------------------- evaluation on the test users
from pref_lab import user_auc
llm = {(u, r): p for (s, u), d in done.items() for r, p in zip(d['r'], d['p'])}
m4_mask = np.isin(test['u'].values, m4_users)
T = test[m4_mask]
have = np.array([(u, r) in llm for u, r in zip(T['u'].values, T['r'].values)])
T = T[have]
y = T['y'].values == 1
p_llm = np.array([llm[(u, r)] for u, r in zip(T['u'].values, T['r'].values)])
p_xgb = ns['test_prob'][m4_mask][have]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
# blend weight on the validation users (XGBoost's out-of-sample validation scores)
V = val_rows.reset_index(drop=True)
vmask = np.array([(u, r) in llm for u, r in zip(V['u'].values, V['r'].values)])
yv = V['y'].values[vmask] == 1
pv_llm = np.array([llm[(u, r)] for u, r in zip(V['u'].values[vmask], V['r'].values[vmask])])
pv_xgb = ns['val_prob'][vmask] if 'val_prob' in ns and len(ns['val_prob']) == len(V) else None
grid = np.linspace(0, 1, 21)
if pv_xgb is not None and vmask.any():
    w = float(grid[np.argmax([roc_auc_score(yv, g * lg(pv_llm) + (1 - g) * lg(pv_xgb)) for g in grid])])
else:
    w = float('nan')
p_blend = w * lg(p_llm) + (1 - w) * lg(p_xgb) if w == w else None
u_ids = T['u'].values
rows_of = [np.flatnonzero(u_ids == u) for u in np.unique(u_ids)]
rb = np.random.default_rng(1)
diff, dblend, dpu = [], [], []
for _ in range(1000):
    idx = np.concatenate([rows_of[k] for k in rb.integers(0, len(rows_of), len(rows_of))])
    base = roc_auc_score(y[idx], p_xgb[idx])
    diff.append(roc_auc_score(y[idx], p_llm[idx]) - base)
    if p_blend is not None:
        dblend.append(roc_auc_score(y[idx], p_blend[idx]) - base)
iv = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]
# per-user ROC AUC difference: bootstrap over the users who have both classes
both = [k for k in rows_of if 0 < y[k].sum() < len(k)]
pu = lambda p, k: roc_auc_score(y[k], p[k])
du = np.array([pu(p_llm, k) - pu(p_xgb, k) for k in both])
dpu = [du[rb.integers(0, len(du), len(du))].mean() for _ in range(2000)]
res = {'model': MODEL, 'variant': VAR, 'test_users': int(len(rows_of)), 'test_examples': int(len(T)),
       'missing_examples': int((~have).sum()), 'disliked_pct': float(100 * (~y).mean()),
       'per_user_users': len(both), 'val_users_answered': int(len({u for s, u in done if s == 'val'})),
       'roc_auc': {'llm': float(roc_auc_score(y, p_llm)), 'xgb': float(roc_auc_score(y, p_xgb)),
                   'blend': float(roc_auc_score(y, p_blend)) if p_blend is not None else None},
       'per_user': {'llm': float(user_auc(u_ids, y, p_llm)), 'xgb': float(user_auc(u_ids, y, p_xgb)),
                    'blend': float(user_auc(u_ids, y, p_blend)) if p_blend is not None else None},
       'llm_minus_xgb_ci': iv(diff), 'blend_minus_xgb_ci': iv(dblend) if dblend else None,
       'per_user_llm_minus_xgb': float(du.mean()), 'per_user_llm_minus_xgb_ci': iv(dpu), 'w_blend': w,
       'mean_p_liked': float(p_llm[y].mean()), 'mean_p_disliked': float(p_llm[~y].mean()),
       'tokens_in': int(sum(v.get('tokens_in') or 0 for v in done.values())),
       'tokens_out': int(sum((v.get('tokens_out') or 0) + (v.get('tokens_think') or 0) for v in done.values())),
       'minutes': (time.time() - T0) / 60}
json.dump(res, open(OUT, 'w'), indent=1)
log(json.dumps(res, indent=1))
