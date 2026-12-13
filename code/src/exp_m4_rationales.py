# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Teacher explanations for M4 with reasoning (Milestone 3 feedback: "require the model to explain its justification").
For each of M4's 12,000 fine-tuning examples (training users only; same rows and seed as the notebook), Gemini reads
M4's prompt and the true answer and writes a short explanation that points to evidence in the prompt, as in
distilling step-by-step (Hsieh et al., 2023). exp_m4_reason.py then trains nanochat to give such an explanation
before its Yes/No answer. Only public Food.com data is sent (recipe names, ingredients, anonymous users' stars).
Answers are cached in results/dev_work/m4_rationales.jsonl, so a rerun resumes.
usage: python exp_m4_rationales.py [--workers 8] [--per-call 8] [--limit N]"""
import argparse, ast, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from dev_env import load_env, ROOT

ap = argparse.ArgumentParser()
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--per-call', type=int, default=8)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--model', default='gemini-3.8-flash')
args = ap.parse_args()
OUT = os.path.join(ROOT, 'results', 'dev_work', 'm4_rationales.jsonl')
API = 'https://generativelanguage.googleapis.com/v1beta'
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)


def api_key():
    k = os.environ.get('GEMINI_API_KEY')
    if not k and sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as h:
            k = winreg.QueryValueEx(h, 'GEMINI_API_KEY')[0]
    return k


HDR = {'x-goog-api-key': api_key(), 'Content-Type': 'application/json'}

# ---------------------------------------------------------------- M4's fine-tuning rows and texts (m4_cells.py)
ns = load_env()
train, recipes, history = ns['train'], ns['recipes'], ns['history']
rt = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients']).set_index('id').loc[recipes['id']]
recipe_name = rt['name'].fillna('').str.split().str.join(' ').values
recipe_ingr = [', '.join(ast.literal_eval(s)) for s in rt['ingredients']]
history_text = {u: '\n'.join('- ' + recipe_name[r] + ': ' + str(s) + ' stars' for r, s in zip(h['r'], h['rating']))
                for u, h in history.groupby('u')}
rng = np.random.default_rng(0)                                    # lm_seed
fit_rows = train.iloc[ns['fit_idx']]
liked_rows, disliked_rows = fit_rows[fit_rows['y'] == 1], fit_rows[fit_rows['y'] == -1]
n_half = min(12000 // 2, len(disliked_rows))
ft_train = pd.concat([liked_rows.iloc[rng.choice(len(liked_rows), n_half, replace=False)],
                      disliked_rows.iloc[rng.choice(len(disliked_rows), n_half, replace=False)]])
ft_train = ft_train.iloc[rng.permutation(len(ft_train))]
rows = list(zip(ft_train['u'].values, ft_train['r'].values, ft_train['y'].values == 1))
if args.limit:
    rows = rows[:args.limit]


def case_text(u, r):
    return ('A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + history_text[u] +
            '\n\nNew recipe: ' + recipe_name[r] + '\nIngredients: ' + recipe_ingr[r])


INTRO = ('Each case below shows a Food.com user\'s star ratings of ten recipes, a new recipe they cooked later, and the '
         'true answer to the question "Will this user rate the new recipe 4 or 5 stars?". For each case, write the '
         'short explanation (one or two sentences, at most 40 words) that a careful reader could give before knowing '
         'the answer: point to evidence in the ratings and the recipe (the user\'s rating habits, similar recipes they '
         'liked or disliked, ingredients or kind of dish) that supports the true answer. Do not say that you were told '
         'the answer, and do not mention the new recipe\'s actual rating.\n')
SCHEMA = {'type': 'OBJECT', 'properties': {'answers': {'type': 'ARRAY', 'items': {
    'type': 'OBJECT', 'properties': {'n': {'type': 'INTEGER'}, 'why': {'type': 'STRING'}}, 'required': ['n', 'why']}}},
    'required': ['answers']}
done = {}
if os.path.exists(OUT):
    for line in open(OUT, encoding='utf-8'):
        d = json.loads(line)
        done[(d['u'], d['r'])] = d
lock = threading.Lock()


def ask(chunk):
    q = INTRO + ''.join('\n=== Case %d\n%s\nTrue answer: %s\n' % (i, case_text(u, r), 'Yes' if y else 'No')
                        for i, (u, r, y) in enumerate(chunk, 1))
    for thinking in ({'thinkingBudget': 0}, None):
        cfg = {'temperature': 0, 'responseMimeType': 'application/json', 'responseSchema': SCHEMA}
        if thinking:
            cfg['thinkingConfig'] = thinking
        body = {'contents': [{'role': 'user', 'parts': [{'text': q}]}], 'generationConfig': cfg}
        wait = 5
        for _ in range(8):
            try:
                resp = requests.post('%s/models/%s:generateContent' % (API, args.model), headers=HDR, json=body, timeout=180)
            except requests.RequestException:
                time.sleep(wait); wait = min(2 * wait, 120); continue
            if resp.status_code in (429, 500, 503):
                time.sleep(wait); wait = min(2 * wait, 120); continue
            break
        if resp.status_code == 400 and thinking:          # this model cannot turn thinking off: ask again with it on
            continue
        if resp.status_code != 200:
            return [], 'http %s %s' % (resp.status_code, resp.text[:200])
        try:
            js = resp.json()
            got = {int(a['n']): a['why'].strip() for a in json.loads(js['candidates'][0]['content']['parts'][0]['text'])['answers']}
            usage = js.get('usageMetadata', {})
            out = [dict(u=int(u), r=int(r), liked=bool(y), why=got[i]) for i, (u, r, y) in enumerate(chunk, 1) if got.get(i)]
            return out, 'tokens %s/%s' % (usage.get('promptTokenCount'), (usage.get('candidatesTokenCount') or 0) + (usage.get('thoughtsTokenCount') or 0))
        except (KeyError, IndexError, ValueError, TypeError) as e:
            return [], 'parse %s' % str(e)[:200]
    return [], 'no answer'


todo = [x for x in rows if (int(x[0]), int(x[1])) not in done]
chunks = [todo[i:i + args.per_call] for i in range(0, len(todo), args.per_call)]
log('%d examples to explain (%d cached), %d requests' % (len(todo), len(done), len(chunks)))
n_err = 0
with ThreadPoolExecutor(args.workers) as ex, open(OUT, 'a', encoding='utf-8') as f:
    for i, (out, info) in enumerate(ex.map(ask, chunks)):
        with lock:
            for d in out:
                f.write(json.dumps(d) + '\n'); done[(d['u'], d['r'])] = d
            f.flush()
        if not out:
            n_err += 1
            if n_err <= 5:
                log('  error:', info)
            if n_err >= 20 and n_err > 0.3 * (i + 1):
                sys.exit('too many errors; stopping')
        if i < 2 or (i + 1) % 100 == 0:
            log('  %d / %d requests (%s)' % (i + 1, len(chunks), info))
log('explanations for %d of %d examples' % (sum((int(u), int(r)) in done for u, r, _ in rows), len(rows)))
for d in list(done.values())[:4]:
    log('  %s: %s' % ('Yes' if d['liked'] else 'No', d['why']))
