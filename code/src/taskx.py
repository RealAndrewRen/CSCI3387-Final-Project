# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Task X: an evaluator for constraint-aware recommendations, and the same requests put to Claude
import json, math, re
import numpy as np
import pandas as pd

TASKX_DIETS = ['vegetarian', 'gluten-free', 'dairy-free', 'nut-free']
TASKX_N_CAND = 100
CLAUDE_MODEL = 'claude-opus-5-5'


def taskx_requests(B, hist, targ, test_users, n=100, seed=5):
    """n requests from test users. hist / targ: rating tables with u, item, y (1 = liked), rank."""
    rng = np.random.default_rng(seed)
    I01, name = B['ingredients_01'], B['recipe_name']
    reqs = []
    for u in rng.permutation(test_users):
        h = hist[hist['u'] == u].sort_values('rank')
        t = targ[(targ['u'] == u) & (targ['y'] == 1)]
        liked, disliked = h['item'][h['y'] == 1].tolist(), h['item'][h['y'] != 1].tolist()
        if len(liked) < 2 or len(t) == 0:
            continue
        r = int(t['item'].values[rng.integers(len(t))])
        own = [j for j in I01.indices[I01.indptr[r]:I01.indptr[r + 1]] if not B['is_staple'][j]]
        if len(own) < 4 or r in liked + disliked:
            continue
        drop = set(rng.choice(own, 2, replace=False).tolist())
        keep = [j for j in own if j not in drop]
        soon = set(rng.choice(keep, min(2, len(keep)), replace=False).tolist())
        pantry = {str(B['col_name'][j]): (int(rng.integers(1, 4)) if j in soon else None) for j in keep}
        ok_diets = [d for d in TASKX_DIETS if not B['banned_by_diet'][d][r]]
        diet = [str(rng.choice(ok_diets))] if ok_diets and rng.random() < 0.5 else []
        reqs.append({'id': len(reqs), 'user': int(u), 'liked': [int(x) for x in liked], 'disliked': [int(x) for x in disliked],
                     'liked_names': [str(name[x]) for x in liked], 'disliked_names': [str(name[x]) for x in disliked],
                     'pantry': pantry, 'budget': float(max(1, math.ceil(B['col_price'][list(drop)].sum()))),
                     'max_minutes': int(max(15, 15 * math.ceil(B['minutes'][r] / 15))), 'diet': diet,
                     'hidden': r, 'hidden_name': str(name[r]), 'dropped': [str(B['col_name'][j]) for j in drop]})
        if len(reqs) == n:
            break
    return reqs


def taskx_pref(ra, B, liked, disliked, cand):
    """The app's preference term for a person who named these recipes."""
    return ra.preference(B, liked, disliked, np.asarray(cand))


def taskx_ours(ra, B, reqs, seed=7, weights=None):
    """Our top 10 for each request, and the taste test."""
    rng = np.random.default_rng(seed)
    w = dict(ra.DEFAULT_WEIGHTS) if weights is None else weights
    out = []
    for q in reqs:
        res = ra.rank_recipes(B, q['pantry'], lambda c: taskx_pref(ra, B, q['liked'], q['disliked'], c), weights=w,
                              budget=q['budget'], diet=q['diet'], max_minutes=q['max_minutes'])
        ranked = [int(r) for r in res['recipes'] if r not in q['liked'] + q['disliked']] if res['feasible'] else []
        seen = set(q['liked'] + q['disliked'] + [q['hidden']])
        others = []
        while len(others) < TASKX_N_CAND - 1:
            r = int(rng.integers(len(B['recipe_name'])))
            if r not in seen and r not in others:
                others.append(r)
        cand = [int(r) for r in rng.permutation([q['hidden']] + others)]
        s = taskx_pref(ra, B, q['liked'], q['disliked'], cand)
        out.append({'id': q['id'], 'feasible': int(res['feasible']), 'top10': ranked[:10],
                    'candidates': cand, 'ours_on_candidates': [cand[i] for i in np.argsort(-s, kind='stable')],
                    'popularity_on_candidates': sorted(cand, key=lambda r: -B['S']['pop_count'][r])})
    return out


# what Claude is asked
def taskx_readable(B, term):
    """A pantry item as people write it."""
    if B is None or 'display_name' not in B:
        return term
    j = np.flatnonzero(B['col_name'] == term)
    return str(B['display_name'][j[0]]) if len(j) and B['display_name'][j[0]] else term


def taskx_describe(q, B=None):
    lines = ['Recipes I have cooked and liked: ' + '; '.join(q['liked_names'][:10]) + '.']
    if q['disliked_names']:
        lines.append('Recipes I have cooked and did not like: ' + '; '.join(q['disliked_names'][:10]) + '.')
    items = ['%s (use within %d day%s)' % (taskx_readable(B, k), d, '' if d == 1 else 's') if d else taskx_readable(B, k)
             for k, d in q['pantry'].items()]
    lines.append('In my kitchen: ' + ', '.join(items) + '. I also have salt, pepper, water and cooking oil.')
    lines.append('I can spend at most $%.0f on extra groceries, and I have at most %d minutes.' % (q['budget'], q['max_minutes']))
    if q['diet']:
        lines.append('Diet: %s.' % ', '.join(q['diet']))
    return '\n'.join(lines)


def taskx_prompt_free(q, B=None):
    return ('I want to cook something. My situation:\n' + taskx_describe(q, B) +
            '\n\nSuggest 10 recipes, best first, that I can make within these limits and that I would enjoy. For each, '
            'give its name, its full ingredient list (ingredient names only, no amounts), the total time in minutes, '
            'the ingredients I would need to buy, and their estimated total cost in US dollars.')


def taskx_prompt_rank(q, cand, B):
    I01 = B['ingredients_01']
    ingr = lambda r: ', '.join(B['col_name'][j] for j in I01.indices[I01.indptr[r]:I01.indptr[r + 1]])
    listing = '\n'.join('%d. %s (ingredients: %s)' % (i + 1, B['recipe_name'][r], ingr(r)) for i, r in enumerate(cand))
    taste = 'Recipes I have cooked and liked: ' + '; '.join(q['liked_names'][:10]) + '.'
    if q['disliked_names']:
        taste += '\nRecipes I have cooked and did not like: ' + '; '.join(q['disliked_names'][:10]) + '.'
    return (taste + '\n\nHere are %d recipes from Food.com:\n%s\n\nWhich 10 of them am I most likely to cook next? '
            'Rank them, most likely first, and answer with their numbers.' % (len(cand), listing))


TASKX_FREE_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['recipes'], 'properties': {
    'recipes': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
                'required': ['name', 'ingredients', 'minutes', 'to_buy', 'estimated_cost_usd'], 'properties': {
                    'name': {'type': 'string'}, 'ingredients': {'type': 'array', 'items': {'type': 'string'}},
                    'minutes': {'type': 'integer'}, 'to_buy': {'type': 'array', 'items': {'type': 'string'}},
                    'estimated_cost_usd': {'type': 'number'}}}}}}
TASKX_RANK_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['ranking'],
                     'properties': {'ranking': {'type': 'array', 'items': {'type': 'integer'}}}}


def taskx_ask_claude_api(prompt, schema, client=None):
    """One question to Claude through the Anthropic API, answered as JSON."""
    import anthropic
    client = client or anthropic.Anthropic()
    try:
        resp = client.beta.messages.create(
            model=CLAUDE_MODEL, max_tokens=16000, betas=['server-side-fallback-2026-07-01'], fallbacks='default',
            output_config={'effort': 'medium', 'format': {'type': 'json_schema', 'schema': schema}},
            messages=[{'role': 'user', 'content': prompt}])
    except anthropic.RateLimitError as e:
        return None, 'rate limited: %s' % e
    except anthropic.APIStatusError as e:
        return None, 'API error %s: %s' % (e.status_code, e)
    except anthropic.APIConnectionError as e:
        return None, 'connection error: %s' % e
    if resp.stop_reason == 'refusal':
        return None, 'refusal'
    text = ''.join(b.text for b in resp.content if b.type == 'text')
    return json.loads(text), '%s; %d input + %d output tokens' % (resp.model, resp.usage.input_tokens, resp.usage.output_tokens)


# the evaluator
_TASKX_OTHER = (r'\b(peanut|almond|apple|cocoa|coconut|cashew|hazelnut|nut|pumpkin|sesame|soy|rice|oat|hemp|'
                r'chocolate|condensed|evaporated|powdered|dried|cream of)\b')
_TASKX_PART = r'(clove|white|yolk|half|halves|leaf|leaves|floret|rib|stalk|fillet|heart|wedge|piece|chunk|kernel)s?'
_norm = lambda s: ' '.join(re.sub(r'[^a-z\- ]', ' ', str(s).lower()).split())


def taskx_uses(term, s):
    """The app's pantry rule on a free-text ingredient."""
    term, s = _norm(term), _norm(s)
    m = re.search(r'(^|\s)' + re.escape(term) + r'(e?s)?(\s' + _TASKX_PART + r')?$', s)
    return bool(m) and not re.search(_TASKX_OTHER, s.replace(term, ''))


def taskx_canonical(B):
    """(cleaned name, is it a staple) of an ingredient string from Food.com's dictionary, or None."""
    d = B.get('ingr_dict') if B is not None else None
    if not d:
        return lambda s: None
    return lambda s: (lambda j: None if j is None else (str(B['col_name'][j]), bool(B['is_staple'][j])))(
        d.get(' '.join(str(s).lower().split())))


def taskx_check(rules, q, ingredients, minutes, canon=None):
    """One recipe against one request."""
    canon = canon or (lambda s: None)
    ings = [' '.join(str(x).lower().split()) for x in ingredients]
    groups = [g for d in q['diet'] for g in rules['diets'][d]]
    diet_ok = not any(rules['breaks_rule'](s, g) for s in ings for g in groups)
    uses = lambda t, s: taskx_uses(t, s) or (canon(s) is not None and taskx_uses(t, canon(s)[0]))
    used = [t for t in q['pantry'] if any(uses(t, s) for s in ings)]
    staple = lambda s: s in rules['staples'] or (canon(s) is not None and canon(s)[1]) or re.fullmatch(
        r'(kosher |sea |table )?salt|(fresh |freshly )?(ground )?(black )?pepper|water|.*oil|cooking spray', s)
    buy = [s for s in ings if not staple(s) and not any(uses(t, s) for t in q['pantry'])]
    price = lambda s: next((rules['bls_price'](it) if it else rules['fallback_price']
                            for pat, it in rules['price_rules'] if re.search(pat, s)), rules['fallback_price'])
    cost = float(sum(price(s) for s in buy))
    soon = [t for t, d in q['pantry'].items() if d]
    time_ok = minutes is not None and minutes <= q['max_minutes']
    return {'diet_ok': diet_ok, 'share_used': len(used) / len(q['pantry']),
            'expiring_used': sum(t in used for t in soon) / max(1, len(soon)), 'cost': cost,
            'within_budget': cost <= q['budget'] + 1e-9, 'time_ok': time_ok,
            'feasible': diet_ok and cost <= q['budget'] + 1e-9 and time_ok and len(used) > 0}


def taskx_evaluate(rules, B, reqs, ours, raw_ingr, free=None, rank=None, use_dictionary=True):
    """Constraint table, taste table and random HR@10."""
    canon = taskx_canonical(B) if use_dictionary else None
    reqs = {q['id']: q for q in reqs}
    ours = {o['id']: o for o in ours}
    free, rank = free or {}, rank or {}
    rows = []
    for i, q in reqs.items():
        lists = {'our recommender': [(B['recipe_name'][r], raw_ingr(r), int(B['minutes'][r]), None) for r in ours[i]['top10']]}
        if i in free:
            lists['Claude, free-form'] = [(x['name'], x['ingredients'], x['minutes'], x['estimated_cost_usd'])
                                          for x in free[i]['recipes'][:10]]
        for system, lst in lists.items():
            checks = [taskx_check(rules, q, ings, mins, canon) for _, ings, mins, _ in lst]
            if not checks:
                continue
            c = pd.DataFrame(checks)
            claimed = [est for *_, est in lst if est is not None]
            rows.append({'request': i, 'system': system, 'feasible': c['feasible'].mean(),
                         'diet violations': (~c['diet_ok']).sum() if q['diet'] else np.nan,
                         'within budget': c['within_budget'].mean(), 'within time': c['time_ok'].mean(),
                         'pantry share used': c['share_used'].mean(), 'expiring items used': c['expiring_used'].mean(),
                         'own cost estimate minus ours ($)': float(np.mean(np.array(claimed) - c['cost'].values[:len(claimed)])) if claimed else np.nan})
    cols = ['feasible', 'diet violations', 'within budget', 'within time', 'pantry share used', 'expiring items used',
            'own cost estimate minus ours ($)']
    table = pd.DataFrame(rows).groupby('system').agg(**{k: (k, 'mean') for k in cols}, requests=('request', 'size'))
    rk = []
    for i, o in ours.items():
        cand = o['candidates']
        orders = {'our preference term': o['ours_on_candidates'], 'popularity': o['popularity_on_candidates']}
        if i in rank:
            nums = [k for k in rank[i]['ranking'] if 1 <= k <= len(cand)]
            orders['Claude'] = [cand[k - 1] for k in dict.fromkeys(nums)]
        for system, order in orders.items():
            pos = order.index(reqs[i]['hidden']) + 1 if reqs[i]['hidden'] in order else None
            rk.append({'request': i, 'system': system, 'hit@10': pos is not None and pos <= 10})
    taste = pd.DataFrame(rk).groupby('system').agg(**{'HR@10 among the candidates': ('hit@10', 'mean'),
                                                      'requests': ('request', 'size')})
    return table, taste, 10 / TASKX_N_CAND
