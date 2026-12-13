# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiment (Milestone 2 feedback): "Task X", an evaluator for constraint-aware recommendations, and Claude
solving the same requests "straight up". The logic is in taskx.py, which the notebook also uses; this script adds the
stages, the files and the Claude calls (results in ../results/llm_baseline/):
  requests   build the requests from the choice split's test users (loads the Milestone 2 environment: run alone)
             --dev: from any Food.com users instead (light; only for testing this script)
  ours       our recommender (the saved app, default weights) on every request, and the taste test
  claude     Claude on every request, two ways: free-form (the constraint task), and ranking the same 100
             candidates from the person's likes and dislikes only (the taste task)
             --backend api (Anthropic SDK; needs ANTHROPIC_API_KEY) or cli (the claude command, the user's plan)
             --limit K: only the first K requests. Answers are cached, so a stopped run resumes.
  evaluate   score every system with the evaluator; writes summary.json and the prompts for a manual study
usage: python exp_llm_baseline.py requests|ours|claude|evaluate [--n 100] [--dev] [--backend api|cli] [--limit K] [--tag NAME]"""
import ast, json, os, re, subprocess, sys, time
import numpy as np, pandas as pd
from taskx import (taskx_requests, taskx_ours, taskx_evaluate, taskx_prompt_free, taskx_prompt_rank, taskx_ask_claude_api,
                   TASKX_FREE_SCHEMA, TASKX_RANK_SCHEMA, CLAUDE_MODEL)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'llm_baseline')
BUNDLE = os.path.join(HERE, '..', 'recipe_app_bundle')
stage = sys.argv[1] if len(sys.argv) > 1 else 'evaluate'
arg = lambda flag, default: sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
DEV = '--dev' in sys.argv
os.makedirs(OUT, exist_ok=True)
TAG = arg('--tag', '')                        # e.g. --tag n1000: a separate set of files (n1000_requests.json, ...)
path_of = lambda name: os.path.join(OUT, ('dev_' if DEV else '') + (TAG + '_' if TAG else '') + name)
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)


def load_app():
    sys.path.insert(0, BUNDLE)
    import recipe_app as ra
    import joblib
    B = joblib.load(os.path.join(BUNDLE, ra.BUNDLE_FILE))
    B['match_cache'], B['extra_cache'] = {}, {}       # recomputed with the current matching rules
    ra._start_learning(B, None)                       # default weights (ignore ratings given in the app)
    return ra, B


def foodcom_file(name):
    import kagglehub
    return os.path.join(kagglehub.dataset_download('shuyangli94/food-com-recipes-and-user-interactions'), name)


def build_requests(n):
    ra, B = load_app()
    if DEV:                                           # any users with enough ratings (testing only)
        R = pd.read_csv(foodcom_file('RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'date', 'rating'])
        row_of = pd.Series(np.arange(len(B['recipe_ids'])), index=B['recipe_ids'])
        R = R[R['recipe_id'].isin(row_of.index) & (R['rating'] > 0)].sort_values(['user_id', 'date'])
        R['item'] = row_of.loc[R['recipe_id']].values
        R['rank'] = R.groupby('user_id').cumcount()
        R['y'] = (R['rating'] >= 4).astype(int)
        R = R[R.groupby('user_id')['item'].transform('size') >= 15]
        R['u'] = R['user_id']
        hist, targ, test_users = R[R['rank'] < 10], R[(R['rank'] >= 10) & (R['rank'] < 60)], np.unique(R['u'])
    else:                                             # the app's own split (= S_app in the notebook)
        sys.path.insert(0, HERE)
        from dev_env import load_env
        import pref_data
        from pref_lab import make_split
        ns = load_env()
        data, _ = pref_data.foodcom(ns, with_reviews=False)
        R = data['ratings']
        pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
        S = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
        assert len(B['recipe_name']) == S['n_items']
        hist, targ, test_users = S['hist'], S['targ'], np.flatnonzero(S['is_test'])
    reqs = taskx_requests(B, hist, targ, test_users, n)
    json.dump(reqs, open(path_of('requests.json'), 'w'), indent=1)
    log('%d requests (%d with a diet), median budget $%.0f, median time %d min' % (
        len(reqs), sum(bool(q['diet']) for q in reqs), np.median([q['budget'] for q in reqs]),
        np.median([q['max_minutes'] for q in reqs])))


def run_ours():
    ra, B = load_app()
    out = taskx_ours(ra, B, json.load(open(path_of('requests.json'))))
    json.dump(out, open(path_of('ours.json'), 'w'), indent=1)
    log('ours: %d requests, median %d feasible recipes' % (len(out), np.median([o['feasible'] for o in out])))


def ask_claude_cli(prompt, schema):
    """the claude command (Claude Code in print mode) with no tools and a plain system prompt, in an empty folder"""
    empty = os.path.join(OUT, 'empty_dir'); os.makedirs(empty, exist_ok=True)
    cmd = ['claude', '-p', '--tools', '', '--model', CLAUDE_MODEL, '--effort', 'medium', '--output-format', 'json',
           '--json-schema', json.dumps(schema), '--no-session-persistence',
           '--system-prompt', 'You are Claude, a helpful assistant.', prompt]
    p = subprocess.run(cmd, cwd=empty, capture_output=True, text=True, encoding='utf-8', timeout=900)
    if p.returncode != 0:
        return None, 'claude command failed: %s' % (p.stderr or p.stdout)[-500:]
    obj = json.loads(p.stdout)
    ans = obj.get('structured_output')
    if ans is None:
        ans = json.loads(re.sub(r'^```(json)?|```$', '', obj.get('result', '').strip()).strip())
    return ans, 'cli'


def run_claude(backend, limit):
    ra, B = load_app()
    reqs = json.load(open(path_of('requests.json')))
    ours = {o['id']: o for o in json.load(open(path_of('ours.json')))}
    client = None
    if backend == 'api':
        import anthropic
        client = anthropic.Anthropic()
    ask = (lambda p, s: taskx_ask_claude_api(p, s, client)) if backend == 'api' else ask_claude_cli
    for mode in ['free', 'rank']:
        f = path_of('claude_%s.jsonl' % mode)
        done = {json.loads(l)['id'] for l in open(f, encoding='utf-8')} if os.path.exists(f) else set()
        for q in reqs[:limit]:
            if q['id'] in done:
                continue
            prompt = taskx_prompt_free(q, B) if mode == 'free' else taskx_prompt_rank(q, ours[q['id']]['candidates'], B)
            ans, note = ask(prompt, TASKX_FREE_SCHEMA if mode == 'free' else TASKX_RANK_SCHEMA)
            if ans is None:
                log('request %d (%s): %s' % (q['id'], mode, note))
                if note.startswith(('rate limited', 'claude command failed', 'API error 401', 'API error 403')):
                    return
                continue
            with open(f, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'id': q['id'], 'answer': ans, 'note': note}) + '\n')
            log('request %d (%s) answered: %s' % (q['id'], mode, note))


def load_rules():
    """diet word lists, staples and BLS price rules, taken from the notebook's recommender cells (rec_cells.py)"""
    tree = ast.parse(open(os.path.join(HERE, 'rec_cells.py'), encoding='utf-8').read())
    wanted = {'diet_words', 'safe_words', 'diets', 'price_rules', 'staples'}
    nodes = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in wanted for t in n.targets))
             or (isinstance(n, ast.FunctionDef) and n.name in ('breaks_rule', 'bls_price'))]
    import kagglehub
    bls = pd.read_csv(os.path.join(kagglehub.dataset_download('robertritz/average-price-data-bls'), 'average_prices.csv'))
    bls['value'] = pd.to_numeric(bls['value'], errors='coerce')
    bls = bls[(bls['area_name'] == 'U.S. city average') & bls['value'].notna()].sort_values(['year', 'period'])
    bls_latest = bls.groupby('item_name').tail(1)
    g = {'re': re, 'pd': pd, 'np': np, 'bls_latest': bls_latest[bls_latest['year'] >= 2015].set_index('item_name')}
    exec(compile(ast.Module(nodes, []), 'rec_cells_rules', 'exec'), g)
    g['fallback_price'] = float(np.median([g['bls_price'](it) for it in set(it for _, it in g['price_rules']) - {None}]))
    return {k: g[k] for k in ['diets', 'breaks_rule', 'staples', 'price_rules', 'bls_price', 'fallback_price']}


def evaluate():
    rules = load_rules()
    ra, B = load_app()
    raw = pd.read_csv(foodcom_file('RAW_recipes.csv'), usecols=['id', 'ingredients']).set_index('id').reindex(B['recipe_ids'])
    raw_ingr = lambda r: ast.literal_eval(raw['ingredients'].iloc[r])
    reqs = json.load(open(path_of('requests.json')))
    ours = json.load(open(path_of('ours.json')))
    read = lambda m: ({d['id']: d['answer'] for d in map(json.loads, open(path_of('claude_%s.jsonl' % m), encoding='utf-8'))}
                      if os.path.exists(path_of('claude_%s.jsonl' % m)) else {})
    table, taste, random_hr = taskx_evaluate(rules, B, reqs, ours, raw_ingr, read('free'), read('rank'))
    pd.set_option('display.width', 200)
    print(table.round(3).T.to_string()); print(taste.round(3).to_string())
    print('random order: HR@10 %.3f' % random_hr)
    json.dump({'lists': table.reset_index().to_dict('records'), 'ranking': taste.reset_index().to_dict('records'),
               'random_hr10': random_hr, 'n_requests': len(reqs), 'dev': DEV},
              open(path_of('summary.json'), 'w'), indent=1, default=float)
    with open(path_of('manual_study_prompts.md'), 'w', encoding='utf-8') as f:
        f.write('# Requests for the manual Claude study\nPaste each request into Claude and note every problem: wrong '
                'prices, wrong amounts, broken diets, dishes that would not work, ingredients you do not have.\n\n')
        for q in reqs[:20]:
            f.write('## Request %d\n\n%s\n\n' % (q['id'], taskx_prompt_free(q, B)))
    log('evaluated %d requests' % len(reqs))


if __name__ == '__main__':
    n = int(arg('--n', 100))
    {'requests': lambda: build_requests(n), 'ours': run_ours, 'evaluate': evaluate,
     'claude': lambda: run_claude(arg('--backend', 'api'), int(arg('--limit', 10 ** 6)))}[stage]()
